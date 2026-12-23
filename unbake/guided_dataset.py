"""
UnBake on the whole dataset: TRELLIS.2 material stage guided by the SH rebake loss (with visibility, on
observations sampled at 4x texture density, smooth normals) and the 2D roughness / metallic prior of
SuperMat's single-view network on 16 views (unbake/guided_trellis2.py, unbake/prior2d.py, Method.md), with
one prior weight beta. Output per input as the baselines (unbake/predictions.py):

    <output>/<item id>__<lighting name>/textured.glb    prediction
                                       /cond.png        conditioning image
                                       /supermat_sv_*   renders and per-view SuperMat predictions (if SuperMat ran)
                                       /meta.json       settings and losses (written last: marks the input as done)

    python -m unbake.guided_dataset --sm-dir ../SuperMat         # 1024^3, visibility, 4x observations, beta 1
    python -m unbake.guided_dataset --reuse-views-from output/predictions/guided_supermat_sv_b1_1024  # no SuperMat run

Stages, so every model is loaded once:
  1. DINOv3 conditioning of every pending input, then DINOv3 is freed.
  2. SuperMat single-view: 16 renders and predictions per input that has none saved yet; freed.
  3. TRELLIS.2: per item the shape latent once, then per lighting: observations, prior fused from the saved
     per-view predictions (in memory, ~3 s), guided sampling, UV bake, save.
Finished inputs (meta.json) are skipped, so rerunning continues a run. Apart from the predictions only the
per-view SuperMat outputs are stored (~1 MB per input), and only when SuperMat has to run.
"""
import os
import sys

os.environ.setdefault("HF_HOME", "/tmp/hf_cache/")
os.environ["ATTN_BACKEND"] = "xformers"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import gc
import json
import time

import numpy as np
import torch
import trimesh

import unbake.guided_trellis2 as G  # sets up xformers for Blackwell before TRELLIS.2 is imported
from unbake.dataset import UnbakeDataset
from unbake.gltf_io import Glb
from unbake.paths import DATA
from unbake.predictions import PREDICTIONS, input_name
from unbake.prior2d import CHANNELS, Prior2D, fuse, load_supermat_sv, supermat_sv_views
from unbake.reference import PITCH_DEG, YAW_DEG, render_unlit
from unbake.evaluation.metrics import match_materials, material_maps
from unbake.uv_bake import TrellisFrame, merge, to_gltf_images

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--data", default=DATA, help="dataset root")
parser.add_argument("--max-items", type=int, default=None, help="only the first N items")
parser.add_argument("--inputs", default=None, help="file with input names (<item id>__<lighting>), one per line: only these")
parser.add_argument("--fixed-light", action="store_true", help="fit the rebake lighting once and keep it (see Rebake)")
parser.add_argument("--renoise", default=None, help="re-noising after guided steps: t, 1-t or a number (see guided_sample)")
parser.add_argument("--resolution", type=int, default=1024, choices=(512, 1024))
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--beta", type=float, default=1.0, help="share of the 2D prior's normalized gradient per step")
parser.add_argument("--albedo-from", default=None, help="prediction folder (e.g. SuperMat) whose base color guides the sampling")
parser.add_argument("--albedo-weight", type=float, default=0.0, help="share of the 2D base color in the guidance, 0 to 1")
parser.add_argument("--views", type=int, default=16, help="SuperMat single-view renders per input")
parser.add_argument("--guide-t", type=float, nargs=2, default=(0.0, 0.8))
parser.add_argument("--iters", type=int, default=3)
parser.add_argument("--lr", type=float, default=0.05)
parser.add_argument("--huber-delta", type=float, default=0.05)
parser.add_argument("--lr-schedule", choices=("const", "nu", "t"), default="const",
                    help="step size over the guided steps (see guided_trellis2.guided_sample)")
parser.add_argument("--lambda-roughness", type=float, default=1.0)
parser.add_argument("--lambda-metallic", type=float, default=1.0)
parser.add_argument("--visibility", type=int, default=1, choices=(0, 1), help="visibility in the rebake transfer")
parser.add_argument("--supersample", type=int, default=4, help="UV rasterization density of the observations")
parser.add_argument("--normals", default="smooth", choices=("smooth", "face"))
parser.add_argument("--vis-dirs", type=int, default=256)
parser.add_argument("--vis-res", type=int, default=2048)
parser.add_argument("--reuse-views-from", default=None,
                    help="earlier run (same layout) whose per-input SuperMat predictions are read in place instead of "
                         "running SuperMat")
parser.add_argument("--sm-dir", default=None, help="clone of https://github.com/hyj542682306/SuperMat "
                                                   "(only needed for inputs without saved per-view predictions)")
parser.add_argument("--sm-ckpt-dir", default="/tmp/supermat", help="folder with supermat.pth (oyiya/SuperMat)")
parser.add_argument("--cond-from", default=None, help="prediction folder whose base color is rendered as the "
                    "conditioning image instead of the baked input (e.g. a de-lit prediction)")
parser.add_argument("--cfg", type=float, default=1.0, help="CFG strength of the texture stage (1 = off, as released)")
parser.add_argument("--cfg-interval", type=float, nargs=2, default=(0.6, 0.9))
parser.add_argument("--cfg-rescale", type=float, default=0.0)
parser.add_argument("--neg-baked", action="store_true", help="negative condition: the baked input's render (default zeros)")
parser.add_argument("--no-guide", action="store_true", help="no rebake guidance (only the conditioning changes)")
parser.add_argument("--cond-dir", default="/tmp/unbake_conds",
                    help="DINOv3 conditionings until used (~17 MB per input at 1024; regenerated if missing)")
parser.add_argument("--output", default=None,
                    help=f"default: {PREDICTIONS}/guided_supermat_sv_b<beta>[_1024][_vis]_ss<s>[_face]")
args = parser.parse_args()
assert 0 <= args.albedo_weight <= 1 and (args.albedo_from or args.albedo_weight == 0), "--albedo-weight needs --albedo-from"
res = args.resolution
output_dir = args.output or (f"{PREDICTIONS}/guided_supermat_sv_b{args.beta:g}" + ("" if res == 512 else f"_{res}")
                              + (f"_vis_ss{args.supersample}" if args.visibility else f"_ss{args.supersample}")
                              + ("" if args.normals == "smooth" else "_face")
                              + ("" if args.seed == 42 else f"_s{args.seed}"))
obs_kwargs = dict(supersample=args.supersample, normals=args.normals)

dataset = UnbakeDataset(args.data)
items = [dataset[i] for i in range(len(dataset))[:args.max_items]]
out_dir = lambda item, lighting: os.path.join(output_dir, input_name(item, lighting))
pending = [(item, [l for l in item.lightings if not os.path.isfile(os.path.join(out_dir(item, l), "meta.json"))])
           for item in items]
if args.inputs:
    wanted = {l.strip() for l in open(args.inputs) if l.strip()}
    pending = [(item, [l for l in lightings if input_name(item, l) in wanted]) for item, lightings in pending]
pending = [(item, lightings) for item, lightings in pending if lightings]
total = sum(len(l) for _, l in pending)
print(f"{total} predictions to make ({len(items)} items, resolution {res}, beta {args.beta:g}, visibility "
      f"{args.visibility}, supersample {args.supersample}, {args.normals} normals) -> {output_dir}/")
if not total:
    raise SystemExit


def frame_of(glb):
    return TrellisFrame(np.concatenate([p.positions for p in glb.world_primitives()]))


start = time.time()
pipeline = G.load_pipeline(res)
pipeline.tex_slat_sampler_params.update(guidance_strength=args.cfg, guidance_interval=list(args.cfg_interval),
                                        guidance_rescale=args.cfg_rescale)

# ---------------------------------------------------------------- 1. conditioning
print(f"[1/3] Image conditioning (DINOv3) for {total} reference images")
# kept on disk until used (~17 MB per input at 1024: all of them in RAM exceed a 16 GB memory limit)
os.makedirs(args.cond_dir, exist_ok=True)
# (cond, neg_cond) per input; the tag keeps runs with other conditioning options from reusing each other's files
cond_tag = ("_from-" + os.path.basename(os.path.normpath(args.cond_from)) if args.cond_from else "") + \
           ("_negbaked" if args.neg_baked else "")
cond_file = lambda item, lighting: os.path.join(args.cond_dir, f"{res}{cond_tag}_{input_name(item, lighting)}.pt")
with torch.no_grad():
    for item, lightings in pending:
        for lighting in lightings:
            if os.path.isfile(cond_file(item, lighting)) and os.path.isfile(os.path.join(out_dir(item, lighting), "cond.png")):
                continue
            glb = lighting.baked()
            frame = frame_of(glb)
            image = render_unlit(glb, frame)
            os.makedirs(out_dir(item, lighting), exist_ok=True)
            feats = lambda img: pipeline.get_cond([pipeline.preprocess_image(img)], res, include_neg_cond=False)["cond"].cpu()
            baked = feats(image)
            if args.cond_from:
                image = render_unlit(Glb(os.path.join(args.cond_from, input_name(item, lighting), "textured.glb")), frame)
            image.save(os.path.join(out_dir(item, lighting), "cond.png"))
            cond = feats(image) if args.cond_from else baked
            torch.save((cond, baked if args.neg_baked else torch.zeros_like(cond)), cond_file(item, lighting))
pipeline.image_cond_model = None
gc.collect()
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 2. 2D prior: per-view predictions
have_views = lambda d: d is not None and all(os.path.isfile(os.path.join(d, "supermat_sv_pred", f"{k:04d}", f"{c}.png"))
                                             for k in range(args.views) for c in CHANNELS)


def view_dir(item, lighting):
    """Folder with this input's SuperMat per-view predictions, or None."""
    for d in (out_dir(item, lighting),
              os.path.join(args.reuse_views_from, input_name(item, lighting)) if args.reuse_views_from else None):
        if have_views(d):
            return d
    return None


todo = [] if args.beta == 0 else [(item, l) for item, lightings in pending for l in lightings if view_dir(item, l) is None]
print(f"[2/3] SuperMat single-view predictions ({args.views} views) for {len(todo)} inputs"
      + (" (skipped, beta 0)" if args.beta == 0 else ""))
if todo:
    assert args.sm_dir, "inputs without saved SuperMat predictions: pass --sm-dir"
    supermat = load_supermat_sv(args.sm_dir, args.sm_ckpt_dir)
    for n, (item, lighting) in enumerate(todo):
        t0 = time.time()
        supermat_sv_views(lighting.baked_path, out_dir(item, lighting), supermat, args.views, seed=args.seed)
        print(f"  [{n + 1}/{len(todo)}] {item.id[:12]} {lighting.name} ({time.time() - t0:.0f} s)", flush=True)
    del supermat
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def prior_for(item, lighting, obs):
    """Per-voxel prior fused from the saved per-view predictions (nothing is written)."""
    views, _, depths, preds = supermat_sv_views(lighting.baked_path, view_dir(item, lighting), None, args.views)
    value, weight, nviews = fuse(views, depths, preds, obs["centers"], obs["normals"])
    prior = Prior2D(value, weight, {"roughness": args.lambda_roughness, "metallic": args.lambda_metallic})
    return prior, float((nviews >= 2).float().mean())


@torch.no_grad()
def albedo_for(item, lighting, frame, obs):
    """Linear base color of the --albedo-from prediction per observed voxel, sampled exactly like the observations."""
    baked = lighting.baked()
    pred = Glb(os.path.join(args.albedo_from, input_name(item, lighting), "textured.glb"))
    for m, mp in match_materials(baked, pred).items():  # the prediction may number its materials differently
        img = baked.material_base_color_image(m)
        size = baked.image(img).size if img is not None else (1024, 1024)
        baked.set_pbr_textures(m, *to_gltf_images(material_maps(pred, mp, size)))
    path = os.path.join(out_dir(item, lighting), "albedo_target.glb")
    baked.save(path)
    target = G.voxel_observations(Glb(path), frame, res, visibility=False, **obs_kwargs)
    os.remove(path)
    # GPU voxelization is not bit-deterministic: a few voxels near the normal-coherence threshold can differ
    # between two runs on the same mesh. Align the target to the observations; voxels without a target are NaN
    # and left out of the albedo term (Rebake).
    tk, ok = target["keys"], obs["keys"]
    idx = torch.searchsorted(tk, ok).clamp(max=len(tk) - 1)
    hit = tk[idx] == ok
    assert hit.float().mean() > 0.999, f"2D base color covers only {hit.float().mean():.4f} of the observed voxels"
    colors = torch.full((len(ok), 3), float("nan"), device=ok.device)
    colors[hit] = target["colors"][idx[hit]]
    return colors


# ---------------------------------------------------------------- 3. guided material stage
print("[3/3] Guided material stage")
flow = pipeline.models[f"tex_slat_flow_model_{res}"].cuda()
decoder = pipeline.models["tex_slat_decoder"].cuda()
done, skipped = 0, []
for n, (item, lightings) in enumerate(pending):
    glb0 = lightings[0].baked()
    frame = frame_of(glb0)
    positions, _, faces = merge(glb0.world_primitives(), frame)
    with torch.no_grad():
        shape_slat = pipeline.encode_shape_slat(trimesh.Trimesh(vertices=positions, faces=faces, process=False), res)
    print(f"  item {n + 1}/{len(pending)} {item.id[:12]}: {len(faces)} faces, {shape_slat.feats.shape[0]} latent voxels")
    for lighting in lightings:
        t0 = time.time()
        glb = lighting.baked()
        obs = G.voxel_observations(glb, frame, res, visibility=bool(args.visibility), vis_dirs=args.vis_dirs,
                                   vis_res=args.vis_res, **obs_kwargs)
        prior, seen2 = prior_for(item, lighting, obs) if args.beta > 0 else (None, None)
        guide = G.Rebake(obs, res, huber_delta=args.huber_delta, prior=prior, beta=args.beta, fixed_light=args.fixed_light,
                         albedo=albedo_for(item, lighting, frame, obs) if args.albedo_from else None,
                         albedo_weight=args.albedo_weight)
        cond = torch.load(cond_file(item, lighting))
        cond, neg = cond if isinstance(cond, tuple) else (cond, torch.zeros_like(cond))  # files of the older layout
        cond = {"cond": cond.cuda(), "neg_cond": neg.cuda()}
        oom = False
        try:
            slat, history = G.guided_sample(pipeline, flow, decoder, cond, shape_slat,
                                            None if args.no_guide else guide, args.seed, tuple(args.guide_t),
                                            args.iters, args.lr, log=lambda *a: None, lr_schedule=args.lr_schedule,
                                            renoise=args.renoise)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:  # on a MIG slice an OOM can surface as an NVML assert
            if not isinstance(e, torch.cuda.OutOfMemoryError) and "NVML" not in str(e) and "out of memory" not in str(e):
                raise
            oom = True
        if oom:  # cleaned up only here: until the except block ends, its traceback keeps the step's tensors alive
            print(f"    SKIPPED {lighting.name}: GPU out of memory ({shape_slat.feats.shape[0]} latent voxels)", flush=True)
            del obs, prior, guide, cond
            gc.collect()
            torch.cuda.empty_cache()
            flow.cuda()
            skipped.append(input_name(item, lighting))
            continue
        with torch.no_grad():
            pbr = decoder(slat) * 0.5 + 0.5
            _, final = guide(pbr)
        first_loss, n_obs = (history[0]["rebake"] if history else None), len(obs["keys"])
        first_albedo = history[0].get("albedo_mae") if history else None
        del obs, prior, guide, history  # free the observations / prior before the UV bake (nvdiffrast OOM otherwise)
        gc.collect()
        torch.cuda.empty_cache()
        G.write_prediction(lighting.baked_path, frame, pbr, res, os.path.join(out_dir(item, lighting), "textured.glb"))
        meta = {"input": lighting.baked_path, "method": "guided", "prior": "supermat_sv" if args.beta > 0 else None,
                "views": args.views,
                "visibility": args.visibility, "supersample": args.supersample, "normals": args.normals,
                "resolution": res, "seed": args.seed, "beta": args.beta, "guide_t": list(args.guide_t),
                "iters": args.iters, "lr": args.lr, "lr_schedule": args.lr_schedule, "fixed_light": args.fixed_light, "renoise": args.renoise, "huber_delta": args.huber_delta,
                "lambda": {"roughness": args.lambda_roughness, "metallic": args.lambda_metallic},
                "view_yaw": YAW_DEG, "view_pitch": PITCH_DEG,
                "rebake_loss_first": first_loss, "albedo_mae_first": first_albedo, "final": final,
                "albedo_from": args.albedo_from, "albedo_weight": args.albedo_weight,
                "prior_seen_2_views": None if seen2 is None else round(seen2, 4),
                "cond_from": args.cond_from, "cfg": args.cfg, "cfg_interval": list(args.cfg_interval),
                "cfg_rescale": args.cfg_rescale, "neg_baked": args.neg_baked, "guided": not args.no_guide, "observed_voxels": n_obs,
                "time_s": round(time.time() - t0, 1)}
        with open(os.path.join(out_dir(item, lighting), "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        os.remove(cond_file(item, lighting))
        done += 1
        elapsed = time.time() - start
        print(f"    [{done}/{total}] {lighting.name}: rebake {meta['rebake_loss_first'] or float('nan'):.5f} -> {final['rebake']:.5f}, "
              + ", ".join(f"{k} {v:.3f}" for k, v in final.items() if k.startswith("l2d_"))
              + f"  ({meta['time_s']} s; {elapsed / 60:.1f} min, ~{elapsed / done * (total - done) / 60:.0f} min left)",
              flush=True)
        del slat, pbr, cond
        torch.cuda.empty_cache()
    del shape_slat
    torch.cuda.empty_cache()

print(f"Saved {done} predictions to {output_dir}/"
      + (f"; skipped (GPU out of memory): {', '.join(skipped)}" if skipped else ""), flush=True)
retry = int(os.environ.get("UNBAKE_GUIDED_RETRY", "0"))
if skipped and retry < 3:  # a fresh process has unfragmented GPU memory: the skipped inputs usually fit there
    print(f"Retrying {len(skipped)} skipped inputs in a fresh process ({retry + 1}/3)", flush=True)
    os.environ["UNBAKE_GUIDED_RETRY"] = str(retry + 1)
    os.execv(sys.executable, [sys.executable, "-m", "unbake.guided_dataset", *sys.argv[1:]])
