"""Classical de-lighting baselines without a learned prior: the baked texture divided by a shading estimate.

  ao       ambient occlusion: o / AO, with AO the fraction of the hemisphere visible from each texel (shadow maps)
  sh       Lambert shading under order-2 SH lighting with visibility, fitted with a constant base color:
           o / (t^T L), as unbake/delight.py but with no prior prediction
  retinex  o / blur(luminance(o)): the low frequencies of the texture's luminance are taken as shading

Per texel of each material's baked texture (its own resolution), in linear color. The overall brightness is not
observable, so every result keeps the input's mean color per channel. Roughness and metallic are the constants of the
input-as-albedo baseline (0.5 / 0). Written in the prediction layout of unbake/predictions.py.

    python -m unbake.baselines.simple_delight --data data --mode sh --output output/predictions/simple_sh
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from unbake.dataset import UnbakeDataset
from unbake.delight import masked_blur, texels, to_linear, to_srgb
from unbake.evaluation.metrics import material_maps
from unbake.gltf_io import Glb
from unbake.guided_trellis2 import visibility_transfer
from unbake.predictions import INPUT_AS_ALBEDO_CONSTANTS, PREDICTION_FILE, input_name
from unbake.uv_bake import TrellisFrame, merge, to_gltf_images


@torch.no_grad()
def simple_delight(baked: Glb, mode: str, args):
    """Base color maps {material: (H, W, 3) sRGB}."""
    prims = baked.world_primitives()
    frame = TrellisFrame(np.concatenate([p.positions for p in prims]))
    materials = sorted({p.material for p in prims if p.material is not None})
    per_mat, pos, nrm, obs = {}, [], [], []
    for material in materials:
        img = baked.material_base_color_image(material)
        size = baked.image(img).size if img is not None else (1024, 1024)
        mask, p, n = texels([q for q in prims if q.material == material], frame, size)
        o = torch.from_numpy(material_maps(baked, material, size)["base_color"]).cuda()
        per_mat[material] = (mask, o, len(p))
        pos.append(p); nrm.append(n); obs.append(to_linear(o[mask].clamp(0, 1), args.transfer))
    pos, nrm, obs = torch.cat(pos), torch.cat(nrm), torch.cat(obs)

    if mode in ("ao", "sh"):
        positions, _, faces = merge(prims, frame)
        T, ao = visibility_transfer(pos, nrm, positions, faces, args.resolution, args.dirs, args.map_res)
        if mode == "ao":
            shading = ao.reshape(-1, 1).clamp(min=args.floor).expand(-1, 3)
        else:  # lighting fitted with a constant base color (the input's mean), per channel
            c0 = obs.mean(0)
            light = []
            for ch in range(3):
                A = c0[ch] * T
                light.append(torch.linalg.solve(A.T @ A + args.ridge * len(A) * torch.eye(9, device=A.device),
                                                A.T @ obs[:, ch]))
            E = T @ torch.stack(light, -1)
            shading = (E / E.median(0).values.clamp(min=1e-6)).clamp(min=args.floor)
        div = obs / shading
    else:
        div = None

    out, start = {}, 0
    for material in materials:
        mask, o, n = per_mat[material]
        lin = obs[start:start + n]
        if mode == "retinex":
            h, w = mask.shape
            Y = torch.zeros(h, w, 1, device="cuda")
            Y[mask] = (lin @ torch.tensor([0.2126, 0.7152, 0.0722], device="cuda"))[:, None]
            s = args.sigma * max(h, w) / 1024
            S = masked_blur(Y, mask, s)[mask].clamp(min=1e-4)
            d = lin / (S / S.median().clamp(min=1e-6)).clamp(min=args.floor)
        else:
            d = div[start:start + n]
        start += n
        d = d * (lin.mean(0) / d.mean(0).clamp(min=1e-6))  # keep the input's mean color per channel
        bc = o.clone()  # outside the UV islands: the input (keeps its padding)
        bc[mask] = to_srgb(d.clamp(0, 1), args.transfer)
        out[material] = bc.cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--mode", required=True, choices=("ao", "sh", "retinex"))
    ap.add_argument("--output", required=True)
    ap.add_argument("--sigma", type=float, default=16.0, help="retinex: Gaussian sigma in texels at 1024 px")
    ap.add_argument("--floor", type=float, default=0.1, help="lower bound of the shading estimate (relative)")
    ap.add_argument("--dirs", type=int, default=256, help="visibility directions")
    ap.add_argument("--map-res", type=int, default=2048, help="shadow map resolution")
    ap.add_argument("--resolution", type=int, default=1024, help="voxel size for the normal offset of the visibility test")
    ap.add_argument("--ridge", type=float, default=1e-4)
    ap.add_argument("--transfer", choices=("srgb", "gamma"), default="srgb")
    args = ap.parse_args()

    dataset = UnbakeDataset(args.data)
    for index in range(len(dataset)):
        item = dataset[index]
        for lighting in item.lightings:
            out = os.path.join(args.output, input_name(item, lighting))
            if os.path.isfile(os.path.join(out, "meta.json")):
                continue
            t0 = time.time()
            glb = lighting.baked()
            for material, bc in simple_delight(glb, args.mode, args).items():
                h, w = bc.shape[:2]
                rm = {k: np.full((h, w), INPUT_AS_ALBEDO_CONSTANTS[k], np.float32) for k in ("roughness", "metallic")}
                glb.set_pbr_textures(material, *to_gltf_images({"base_color": bc, **rm}))
            os.makedirs(out, exist_ok=True)
            glb.save(os.path.join(out, PREDICTION_FILE))
            with open(os.path.join(out, "meta.json"), "w") as f:
                json.dump({"input": lighting.baked_path, "method": f"simple_{args.mode}", "sigma": args.sigma,
                           "floor": args.floor, "time_s": round(time.time() - t0, 1)}, f, indent=2)
            torch.cuda.empty_cache()
        print(f"{item.id[:12]} done", flush=True)


if __name__ == "__main__":
    main()
