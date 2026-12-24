"""
The UnBake steps over a whole dataset, in the prediction layout of unbake/predictions.py (main.py runs them on one
asset). Every step skips the inputs it has already done, so rerunning continues a run.

    python scripts/pipeline.py sample --data $D --seed 42 --output $P/guided_s42           # --no-guide: unguided
    python scripts/pipeline.py ensemble --members $P/guided_s42 $P/guided_s1 $P/guided_s2 --output $P/guided_ensemble
    python scripts/pipeline.py delight --prior $P/guided_ensemble --output $P/guided_ensemble_delit
    python scripts/pipeline.py supermat-views --data $D --output $P/supermat_views --sm-dir ../SuperMat --ckpt-dir /tmp/supermat
    python scripts/pipeline.py roughness-metallic --data $D --predictions $P --prior-run $P/supermat_views \
        --variants unbake_no_blend=guided_ensemble_delit
    python scripts/pipeline.py blend --a $P/unbake_no_blend --b $P/supermat --w 0.5 --output $P/unbake
"""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch

from unbake import (COND_PITCH_DEG, COND_YAW_DEG, DATA, GUIDE_T, ITERS, LR, PREDICTION_FILE, SUPERSAMPLE, VIS_DIRS,
                    Glb, Rebake, TrellisFrame, UnbakeDataset, blend, conditioning, delight_prediction, ensemble,
                    fused_maps, guided_sample, input_name, is_done, load_pipeline, load_supermat_sv, save_prediction,
                    shape_latent, shared_inputs, supermat_sv_views, voxel_observations, write_prediction,
                    write_roughness_metallic)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def sample(args):
    """TRELLIS.2 material samples of every input, guided by the rebake loss (or not: --no-guide), plus cond.png.
    Stages, so every model is loaded once: 1. DINOv3 conditioning of every pending input (kept in --cond-dir until
    used), then DINOv3 is freed; 2. per item the shape latent once, then per input: observations, sampling, UV bake.
    Inputs that run out of GPU memory are retried in a fresh process (up to 3 times)."""
    res = args.resolution
    items = [i for i in UnbakeDataset(args.data)][:args.max_items]
    out_dir = lambda item, lighting: os.path.join(args.output, input_name(item, lighting))
    pending = [(item, [l for l in item.lightings if not is_done(out_dir(item, l))]) for item in items]
    if args.inputs:
        wanted = {l.strip() for l in open(args.inputs) if l.strip()}
        pending = [(item, [l for l in lightings if input_name(item, l) in wanted]) for item, lightings in pending]
    pending = [(item, lightings) for item, lightings in pending if lightings]
    total = sum(len(l) for _, l in pending)
    print(f"{total} predictions to make ({len(items)} items, resolution {res}, "
          f"{'unguided' if args.no_guide else 'guided'}, seed {args.seed}) -> {args.output}/")
    if not total:
        return
    start = time.time()
    pipeline = load_pipeline(res)

    print(f"[1/2] Image conditioning (DINOv3) for {total} inputs")
    # kept on disk until used (~17 MB per input at 1024: all of them in RAM exceed a 16 GB memory limit)
    os.makedirs(args.cond_dir, exist_ok=True)
    cond_file = lambda item, lighting: os.path.join(args.cond_dir, f"{res}_{input_name(item, lighting)}.pt")
    for item, lightings in pending:
        for lighting in lightings:
            if os.path.isfile(cond_file(item, lighting)) and os.path.isfile(os.path.join(out_dir(item, lighting), "cond.png")):
                continue
            glb = lighting.baked()
            image, cond = conditioning(pipeline, glb, TrellisFrame.of(glb), res)
            os.makedirs(out_dir(item, lighting), exist_ok=True)
            image.save(os.path.join(out_dir(item, lighting), "cond.png"))
            torch.save((cond, torch.zeros_like(cond)), cond_file(item, lighting))  # (cond, negative cond)
    pipeline.image_cond_model = None
    free()

    print(f"[2/2] {'Unguided' if args.no_guide else 'Guided'} material stage")
    flow = pipeline.models[f"tex_slat_flow_model_{res}"].cuda()
    decoder = pipeline.models["tex_slat_decoder"].cuda()
    done, skipped = 0, []
    for n, (item, lightings) in enumerate(pending):
        glb0 = lightings[0].baked()
        frame = TrellisFrame.of(glb0)
        shape_slat = shape_latent(pipeline, glb0, frame, res)
        print(f"  item {n + 1}/{len(pending)} {item.id[:12]}: {shape_slat.feats.shape[0]} latent voxels")
        for lighting in lightings:
            t0 = time.time()
            obs = voxel_observations(lighting.baked(), frame, res)
            guide = Rebake(obs, res)  # also scores the unguided sample
            cond, neg = torch.load(cond_file(item, lighting))
            cond = {"cond": cond.cuda(), "neg_cond": neg.cuda()}
            oom = False
            try:
                slat, history = guided_sample(pipeline, flow, decoder, cond, shape_slat,
                                                None if args.no_guide else guide, args.seed)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:  # on a MIG slice an OOM can be an NVML assert
                if not isinstance(e, torch.cuda.OutOfMemoryError) and "NVML" not in str(e) and "out of memory" not in str(e):
                    raise
                oom = True
            if oom:  # cleaned up only here: until the except block ends, its traceback keeps the step's tensors alive
                print(f"    SKIPPED {lighting.name}: GPU out of memory ({shape_slat.feats.shape[0]} latent voxels)", flush=True)
                del obs, guide, cond
                free()
                flow.cuda()
                skipped.append(input_name(item, lighting))
                continue
            with torch.no_grad():
                pbr = decoder(slat) * 0.5 + 0.5
                _, final = guide(pbr)
            first_loss, n_obs = (history[0]["rebake"] if history else None), len(obs["keys"])
            del obs, guide, history  # free the observations before the UV bake (nvdiffrast OOM otherwise)
            free()
            write_prediction(lighting.baked_path, frame, pbr, res, os.path.join(out_dir(item, lighting), PREDICTION_FILE))
            meta = {"input": lighting.baked_path, "method": "trellis2", "guided": not args.no_guide, "seed": args.seed,
                    "resolution": res, "guide_t": list(GUIDE_T), "iters": ITERS, "lr": LR, "lr_schedule": "nu",
                    "supersample": SUPERSAMPLE, "view_yaw": COND_YAW_DEG, "view_pitch": COND_PITCH_DEG,
                    "rebake_loss_first": first_loss, "final": final, "observed_voxels": n_obs,
                    "time_s": round(time.time() - t0, 1)}
            with open(os.path.join(out_dir(item, lighting), "meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            os.remove(cond_file(item, lighting))
            done += 1
            elapsed = time.time() - start
            print(f"    [{done}/{total}] {lighting.name}: rebake {first_loss or float('nan'):.5f} -> {final['rebake']:.5f}"
                  f"  ({meta['time_s']} s; {elapsed / 60:.1f} min, ~{elapsed / done * (total - done) / 60:.0f} min left)",
                  flush=True)
            del slat, pbr, cond
            torch.cuda.empty_cache()
        del shape_slat
        torch.cuda.empty_cache()

    print(f"Saved {done} predictions to {args.output}/"
          + (f"; skipped (GPU out of memory): {', '.join(skipped)}" if skipped else ""), flush=True)
    retry = int(os.environ.get("UNBAKE_SAMPLE_RETRY", "0"))
    if skipped and retry < 3:  # a fresh process has unfragmented GPU memory: the skipped inputs usually fit there
        print(f"Retrying {len(skipped)} skipped inputs in a fresh process ({retry + 1}/3)", flush=True)
        os.environ["UNBAKE_SAMPLE_RETRY"] = str(retry + 1)
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__), *sys.argv[1:]])


def ensemble_step(args):
    """Mean of the members' predictions of every input they all have."""
    members = [Path(d) for d in args.members]
    for name in shared_inputs(*members):
        out = Path(args.output) / name
        if is_done(out):
            continue
        meta = json.loads((members[0] / name / "meta.json").read_text())
        glb = ensemble(meta["input"], [d / name / PREDICTION_FILE for d in members], args.const_rm)
        save_prediction(out, glb, {"input": meta["input"], "method": "ensemble", "const_rm": args.const_rm,
                                   "members": [str(d / name) for d in members]})
        print(name, flush=True)


def delight_step(args):
    """Base color of every input at texture resolution: baked color / shading fitted on the prior prediction."""
    for name in sorted(p.parent.name for p in Path(args.prior).glob("*/meta.json")):  # finished priors only
        out = Path(args.output) / name
        if is_done(out):
            continue
        t0 = time.time()
        meta = json.loads((Path(args.prior) / name / "meta.json").read_text())
        glb, wmean = delight_prediction(meta["input"], Path(args.prior) / name / PREDICTION_FILE, args.shadow, args.split)
        save_prediction(out, glb, {"input": meta["input"], "method": "delight", "prior": str(Path(args.prior) / name),
                                   "shadow": args.shadow, "split": args.split, "transfer": "srgb", "dirs": VIS_DIRS,
                                   "division_weight_mean": round(wmean, 4), "time_s": round(time.time() - t0, 1)})
        print(f"{name[:8]}…{name.split('__')[-1][:20]}: division weight {wmean:.2f}, {time.time() - t0:.0f} s", flush=True)
        free()


def supermat_views_step(args):
    """SuperMat single-view roughness / metallic on 16 views of every input: <output>/<input>/supermat_sv_pred/."""
    model = None  # loaded only if some input still needs it
    for item in UnbakeDataset(args.data):
        for lighting in item.lightings:
            out = Path(args.output) / input_name(item, lighting)
            if (out / "done").exists():
                continue
            model = model or load_supermat_sv(args.sm_dir, args.ckpt_dir)
            supermat_sv_views(lighting.baked_path, out, model)
            (out / "done").write_text("ok\n")
            print(out.name, flush=True)


def roughness_metallic_step(args):
    """The fused 16-view roughness / metallic of every input, written into copies of base prediction folders (the
    fusion runs once per input, for all of them). Stops at the first input with a missing prediction."""
    variants = dict(v.split("=", 1) for v in args.variants)
    for item in UnbakeDataset(args.data):
        for lighting in item.lightings:
            name = input_name(item, lighting)
            outs = {v: os.path.join(args.predictions, v, name, PREDICTION_FILE) for v in variants}
            if all(os.path.isfile(p) for p in outs.values()):
                continue
            ref = os.path.join(args.predictions, next(iter(variants.values())), name, PREDICTION_FILE)
            maps = fused_maps(Glb(ref), lighting.baked_path, os.path.join(args.prior_run, name))
            for v, base in variants.items():
                write_roughness_metallic(os.path.join(args.predictions, base, name, PREDICTION_FILE), maps, outs[v])
            print(name, flush=True)


def blend_step(args):
    """Base color w * A + (1 - w) * B (linear color) of every input both have; roughness / metallic from A."""
    for name in shared_inputs(args.a, args.b):
        out = Path(args.output) / name
        if is_done(out):
            continue
        mp = Path(args.a) / name / "meta.json"
        meta = json.loads(mp.read_text()) if mp.exists() else {}
        meta.update({"method": "blend", "a": args.a, "b": args.b, "w": args.w})
        save_prediction(out, blend(Path(args.a) / name / PREDICTION_FILE, Path(args.b) / name / PREDICTION_FILE, args.w), meta)
    print("done")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    sm = argparse.ArgumentParser(add_help=False)
    sm.add_argument("--sm-dir", required=True, help="clone of https://github.com/hyj542682306/SuperMat")
    sm.add_argument("--ckpt-dir", required=True, help="SuperMat checkpoints (oyiya/SuperMat on Hugging Face)")

    p = sub.add_parser("sample", help=sample.__doc__.split(".")[0])
    p.add_argument("--data", default=DATA, help="dataset root")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resolution", type=int, default=1024, choices=(512, 1024))
    p.add_argument("--no-guide", action="store_true", help="unguided TRELLIS.2 sample (same seed and conditioning)")
    p.add_argument("--max-items", type=int, default=None, help="only the first N items")
    p.add_argument("--inputs", default=None, help="file with input names (<item id>__<lighting>), one per line")
    p.add_argument("--cond-dir", default="/tmp/unbake_conds", help="DINOv3 conditionings until used (one per process)")
    p.set_defaults(run=sample)

    p = sub.add_parser("ensemble", help=ensemble_step.__doc__)
    p.add_argument("--members", nargs="+", required=True, help="prediction folders, one per member")
    p.add_argument("--output", required=True)
    p.add_argument("--const-rm", action="store_true", help="roughness 0.5 and metallic 0 instead of the mean")
    p.set_defaults(run=ensemble_step)

    p = sub.add_parser("delight", help=delight_step.__doc__)
    p.add_argument("--prior", required=True, help="prediction folder with the prior base color per input")
    p.add_argument("--output", required=True)
    p.add_argument("--shadow", type=float, default=0.3, help="shading (relative to the median) below which the prior takes over")
    p.add_argument("--split", type=float, default=4.0, help="Gaussian sigma in texels at 1024 px; 0 = off")
    p.set_defaults(run=delight_step)

    p = sub.add_parser("supermat-views", parents=[sm], help=supermat_views_step.__doc__)
    p.add_argument("--data", required=True, help="dataset root")
    p.add_argument("--output", required=True)
    p.set_defaults(run=supermat_views_step)

    p = sub.add_parser("roughness-metallic", help=roughness_metallic_step.__doc__)
    p.add_argument("--data", required=True, help="dataset root")
    p.add_argument("--predictions", required=True, help="folder with the base prediction folders")
    p.add_argument("--prior-run", required=True, help="supermat-views output")
    p.add_argument("--variants", nargs="+", required=True, help="out_folder=base_folder pairs, below --predictions")
    p.set_defaults(run=roughness_metallic_step)

    p = sub.add_parser("blend", help=blend_step.__doc__)
    p.add_argument("--a", required=True, help="prediction folder: base color weight w, roughness / metallic")
    p.add_argument("--b", required=True, help="prediction folder: base color weight 1 - w")
    p.add_argument("--w", type=float, default=0.5)
    p.add_argument("--output", required=True)
    p.set_defaults(run=blend_step)

    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
