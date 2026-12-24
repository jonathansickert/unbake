"""
TRELLIS.2 material samples of every dataset input, guided by the rebake loss (default) or unguided (--no-guide),
at 1024^3. Output per input in the prediction layout (unbake/predictions.py):

    <output>/<item id>__<lighting name>/textured.glb    the sample, baked into the input's UV layout
                                       /cond.png        conditioning image (unlit render of the baked input)
                                       /meta.json       settings and losses (written last: marks the input as done)

    python -m unbake.method.sample --data data/objaverse --seed 42 --output output/predictions/raw_g_s42
    python -m unbake.method.sample --data data/objaverse --seed 42 --no-guide --output output/predictions/raw_u_s42

Stages, so every model is loaded once:
  1. DINOv3 conditioning of every pending input (kept in --cond-dir until used), then DINOv3 is freed.
  2. TRELLIS.2: per item the shape latent once, then per input: observations, guided sampling, UV bake, save.
Finished inputs (meta.json) are skipped, so rerunning continues a run. Inputs that run out of GPU memory are
retried in a fresh process (up to 3 times).
"""
import os
import sys

import unbake.method.sampling as S  # first: sets up the environment and xformers before TRELLIS.2 is imported

import argparse
import gc
import json
import time

import torch
import trimesh

from unbake.dataset import UnbakeDataset
from unbake.method.rebake import Rebake, SUPERSAMPLE, voxel_observations
from unbake.paths import DATA
from unbake.predictions import input_name
from unbake.render import COND_PITCH_DEG, COND_YAW_DEG, render_unlit
from unbake.uv import TrellisFrame, merge

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--data", default=DATA, help="dataset root")
parser.add_argument("--output", required=True, help="prediction folder")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--resolution", type=int, default=1024, choices=(512, 1024))
parser.add_argument("--no-guide", action="store_true", help="unguided TRELLIS.2 sample (same seed and conditioning)")
parser.add_argument("--max-items", type=int, default=None, help="only the first N items")
parser.add_argument("--inputs", default=None, help="file with input names (<item id>__<lighting>), one per line: only these")
parser.add_argument("--cond-dir", default="/tmp/unbake_conds",
                    help="DINOv3 conditionings until used (~17 MB per input at 1024; regenerated if missing). "
                         "Give every process that runs at the same time its own folder.")
args = parser.parse_args()
res = args.resolution

dataset = UnbakeDataset(args.data)
items = [dataset[i] for i in range(len(dataset))[:args.max_items]]
out_dir = lambda item, lighting: os.path.join(args.output, input_name(item, lighting))
pending = [(item, [l for l in item.lightings if not os.path.isfile(os.path.join(out_dir(item, l), "meta.json"))])
           for item in items]
if args.inputs:
    wanted = {l.strip() for l in open(args.inputs) if l.strip()}
    pending = [(item, [l for l in lightings if input_name(item, l) in wanted]) for item, lightings in pending]
pending = [(item, lightings) for item, lightings in pending if lightings]
total = sum(len(l) for _, l in pending)
print(f"{total} predictions to make ({len(items)} items, resolution {res}, "
      f"{'unguided' if args.no_guide else 'guided'}, seed {args.seed}) -> {args.output}/")
if not total:
    raise SystemExit

start = time.time()
pipeline = S.load_pipeline(res)

# ---------------------------------------------------------------- 1. conditioning
print(f"[1/2] Image conditioning (DINOv3) for {total} inputs")
# kept on disk until used (~17 MB per input at 1024: all of them in RAM exceed a 16 GB memory limit)
os.makedirs(args.cond_dir, exist_ok=True)
cond_file = lambda item, lighting: os.path.join(args.cond_dir, f"{res}_{input_name(item, lighting)}.pt")
with torch.no_grad():
    for item, lightings in pending:
        for lighting in lightings:
            if os.path.isfile(cond_file(item, lighting)) and os.path.isfile(os.path.join(out_dir(item, lighting), "cond.png")):
                continue
            glb = lighting.baked()
            image = render_unlit(glb, TrellisFrame.of(glb))
            os.makedirs(out_dir(item, lighting), exist_ok=True)
            image.save(os.path.join(out_dir(item, lighting), "cond.png"))
            cond = pipeline.get_cond([pipeline.preprocess_image(image)], res, include_neg_cond=False)["cond"].cpu()
            torch.save((cond, torch.zeros_like(cond)), cond_file(item, lighting))  # (cond, negative cond)
pipeline.image_cond_model = None
gc.collect()
torch.cuda.empty_cache()

# ---------------------------------------------------------------- 2. material stage
print(f"[2/2] {'Unguided' if args.no_guide else 'Guided'} material stage")
flow = pipeline.models[f"tex_slat_flow_model_{res}"].cuda()
decoder = pipeline.models["tex_slat_decoder"].cuda()
done, skipped = 0, []
for n, (item, lightings) in enumerate(pending):
    glb0 = lightings[0].baked()
    frame = TrellisFrame.of(glb0)
    positions, _, faces = merge(glb0.world_primitives(), frame)
    with torch.no_grad():
        shape_slat = pipeline.encode_shape_slat(trimesh.Trimesh(vertices=positions, faces=faces, process=False), res)
    print(f"  item {n + 1}/{len(pending)} {item.id[:12]}: {len(faces)} faces, {shape_slat.feats.shape[0]} latent voxels")
    for lighting in lightings:
        t0 = time.time()
        obs = voxel_observations(lighting.baked(), frame, res)
        guide = Rebake(obs, res)  # also scores the unguided sample
        cond, neg = torch.load(cond_file(item, lighting))
        cond = {"cond": cond.cuda(), "neg_cond": neg.cuda()}
        oom = False
        try:
            slat, history = S.guided_sample(pipeline, flow, decoder, cond, shape_slat,
                                            None if args.no_guide else guide, args.seed)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:  # on a MIG slice an OOM can surface as an NVML assert
            if not isinstance(e, torch.cuda.OutOfMemoryError) and "NVML" not in str(e) and "out of memory" not in str(e):
                raise
            oom = True
        if oom:  # cleaned up only here: until the except block ends, its traceback keeps the step's tensors alive
            print(f"    SKIPPED {lighting.name}: GPU out of memory ({shape_slat.feats.shape[0]} latent voxels)", flush=True)
            del obs, guide, cond
            gc.collect()
            torch.cuda.empty_cache()
            flow.cuda()
            skipped.append(input_name(item, lighting))
            continue
        with torch.no_grad():
            pbr = decoder(slat) * 0.5 + 0.5
            _, final = guide(pbr)
        first_loss, n_obs = (history[0]["rebake"] if history else None), len(obs["keys"])
        del obs, guide, history  # free the observations before the UV bake (nvdiffrast OOM otherwise)
        gc.collect()
        torch.cuda.empty_cache()
        S.write_prediction(lighting.baked_path, frame, pbr, res, os.path.join(out_dir(item, lighting), "textured.glb"))
        meta = {"input": lighting.baked_path, "method": "trellis2", "guided": not args.no_guide, "seed": args.seed,
                "resolution": res, "guide_t": list(S.GUIDE_T), "iters": S.ITERS, "lr": S.LR, "lr_schedule": "nu",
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
    os.execv(sys.executable, [sys.executable, "-m", "unbake.method.sample", *sys.argv[1:]])
