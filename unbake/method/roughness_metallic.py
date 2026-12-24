"""
Roughness / metallic from SuperMat's 16 single-view predictions (supermat_views.py), fused directly into the UV
layout of a prediction; its base color, geometry and UV layout stay unchanged.

Per input, the saved per-view predictions are fused per texel of every material, with the cos^2 weighting and depth
test of supermat_views.fuse. Texels no view sees take the nearest seen texel of the same texture. The
metallicRoughness texture of every base prediction is replaced. The script stops at the first input with a missing
prediction.

    python -m unbake.method.roughness_metallic --data data/objaverse --predictions output/predictions \
        --prior-run output/predictions/supermat_sv16 --variants unbake=abl_const_rm ...
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from unbake.dataset import UnbakeDataset
from unbake.gltf import Glb
from unbake.materials import texture_size
from unbake.method.supermat_views import CHANNELS, fuse, supermat_sv_views
from unbake.predictions import PREDICTION_FILE, input_name
from unbake.uv import TrellisFrame, texels


@torch.no_grad()
def fused_maps(pred: Glb, baked_path: str, prior_dir: str):
    """{material: {"roughness", "metallic"}} (H, W) float maps in the prediction's own UV layout."""
    views, _, depths, preds = supermat_sv_views(baked_path, prior_dir, None)  # reads the saved predictions
    prims = pred.world_primitives()
    frame = TrellisFrame.of(pred)
    out = {}
    for material in sorted({p.material for p in prims if p.material is not None}):
        size = texture_size(pred, material)
        mask_t, pos, nrm = texels([p for p in prims if p.material == material], frame, size)
        mask = mask_t.cpu().numpy()
        val, _, nv = fuse(views, depths, preds, pos, nrm)
        seen = nv.cpu().numpy() > 0
        maps = {}
        for c in CHANNELS:
            grid = np.full(mask.shape, np.nan, np.float32)
            grid[mask] = np.where(seen, val[c][:, 0].cpu().numpy(), np.nan)
            if np.isnan(grid).all():
                grid[:] = 0.5 if c == "roughness" else 0.0
            _, (iy, ix) = ndimage.distance_transform_edt(np.isnan(grid), return_indices=True)
            maps[c] = grid[iy, ix]  # also fills outside the islands (no seams under mip filtering)
        out[material] = maps
    return out


def write(base_path, maps, out_path):
    g = Glb(base_path)
    u8 = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    for material, m in maps.items():
        pbr = g.json["materials"][material]["pbrMetallicRoughness"]
        base = g.image(g.json["textures"][pbr["baseColorTexture"]["index"]]["source"]).convert("RGB")
        assert base.size == m["roughness"].shape[::-1], "texture size mismatch"
        mr = Image.fromarray(np.stack([np.full_like(u8(m["roughness"]), 255), u8(m["roughness"]), u8(m["metallic"])], -1), "RGB")
        g.set_pbr_textures(material, base, mr)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    g.save(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="dataset root")
    ap.add_argument("--predictions", required=True, help="folder with the base prediction folders")
    ap.add_argument("--prior-run", required=True, help="supermat_views output: <input>/supermat_sv_pred")
    ap.add_argument("--variants", nargs="+", required=True, help="out_folder=base_folder pairs, below --predictions")
    args = ap.parse_args()
    variants = dict(v.split("=", 1) for v in args.variants)
    dataset = UnbakeDataset(args.data)
    todo = [(item, l) for item in dataset for l in item.lightings]
    start = time.time()
    for n, (item, lighting) in enumerate(todo):
        name = input_name(item, lighting)
        outs = {v: os.path.join(args.predictions, v, name, PREDICTION_FILE) for v in variants}
        if all(os.path.isfile(p) for p in outs.values()):
            continue
        ref = os.path.join(args.predictions, next(iter(variants.values())), name, PREDICTION_FILE)
        maps = fused_maps(Glb(ref), lighting.baked_path, os.path.join(args.prior_run, name))
        for v, base in variants.items():
            write(os.path.join(args.predictions, base, name, PREDICTION_FILE), maps, outs[v])
        print(f"[{n + 1}/{len(todo)}] {name[:8]} {lighting.name} ({time.time() - start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
