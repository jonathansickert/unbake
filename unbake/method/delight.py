"""
De-lighting: the base color at the texture's own resolution as the baked color divided by the shading, with the
lighting fitted on a prior prediction.

The rebake model (rebake.py) explains the bakes well once the base color is right, but it cannot fix the base
color's overall brightness and tint, since the lighting is refit. A prior prediction, the ensemble of samples
(ensemble.py), provides them: the lighting L (order-2 SH, 9 x 3) is fitted with the prior's base color c_p at every
covered texel, and then, in linear color,

    c = o / (t^T L),    t: SH transfer with visibility (rebake.visibility_transfer)

per texel, so details smaller than a voxel come back. Where the shading is weak (deep shadow) the division is
unreliable and the prior takes over: c <- w c + (1 - w) c_p with w = clamp(e / (shadow * median e), 0, 1),
e = mean shading. Low frequencies come from the prior and only details from the division:
c <- blur(c_p) * c / blur(c), a Gaussian of --split texels (at 1024 px) inside the UV islands. Colors are
converted with the sRGB transfer function (as the bakes are written). Roughness and metallic are set to 0.5 / 0
(roughness_metallic.py fills them in).

    python -m unbake.method.delight --prior output/predictions/ens_g --output output/predictions/delit_g
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from unbake.gltf import Glb
from unbake.materials import material_maps, texture_size
from unbake.method.rebake import RIDGE, VIS_DIRS, VIS_RES, fit_light, visibility_transfer
from unbake.predictions import INPUT_AS_ALBEDO_CONSTANTS, PREDICTION_FILE
from unbake.uv import TrellisFrame, merge, texels, to_gltf_images

VOXEL_RESOLUTION = 1024  # voxel size of the normal offset in the visibility test


def to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(x):
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp(min=0.0031308) ** (1 / 2.4) - 0.055)


def masked_blur(img, mask, sigma):
    """Gaussian blur of (H, W, C) inside mask (normalized convolution, nothing bleeds in from outside)."""
    r = int(3 * sigma)
    k = torch.exp(-torch.arange(-r, r + 1, device=img.device, dtype=torch.float32) ** 2 / (2 * sigma ** 2))
    k = (k / k.sum())[None, None]

    def conv(x):  # (C, H, W), separable
        x = F.conv2d(x[:, None], k[..., None], padding=(r, 0))
        return F.conv2d(x, k[:, :, None, :], padding=(0, r))[:, 0]
    m = mask[None].float()
    return (conv(img.permute(2, 0, 1) * m) / conv(m).clamp(min=1e-6)).permute(1, 2, 0)


@torch.no_grad()
def delight(baked: Glb, prior: Glb, shadow: float, split: float):
    """Base color maps {material: (H, W, 3) sRGB} and the mean division weight."""
    prims = baked.world_primitives()
    frame = TrellisFrame.of(baked)
    materials = sorted({p.material for p in prims if p.material is not None})
    per_mat, pos, nrm, obs, kd = {}, [], [], [], []
    for material in materials:
        size = texture_size(baked, material)
        mask, p, n = texels([q for q in prims if q.material == material], frame, size)
        o = torch.from_numpy(material_maps(baked, material, size)["base_color"]).cuda()
        c = torch.from_numpy(material_maps(prior, material, size)["base_color"]).cuda()
        per_mat[material] = (mask, c, len(p))
        pos.append(p); nrm.append(n)
        obs.append(to_linear(o[mask].clamp(0, 1))); kd.append(to_linear(c[mask].clamp(1e-4, 1)))
    pos, nrm, obs, kd = torch.cat(pos), torch.cat(nrm), torch.cat(obs), torch.cat(kd)
    positions, _, faces = merge(prims, frame)
    T, _ = visibility_transfer(pos, nrm, positions, faces, VOXEL_RESOLUTION, VIS_DIRS, VIS_RES)
    E = (T @ fit_light(kd, T, obs, RIDGE)).clamp(min=1e-4)
    e = E.mean(1)
    w = (e / (shadow * e.median().clamp(min=1e-6))).clamp(0, 1)[:, None]
    div = (obs / E).clamp(0, 1)

    out, start = {}, 0
    for material in materials:
        mask, c, n = per_mat[material]
        d, k, wm = div[start:start + n], kd[start:start + n], w[start:start + n]
        start += n
        if split > 0:
            h, wd = mask.shape
            s = split * max(h, wd) / 1024
            D = torch.zeros(h, wd, 3, device="cuda"); D[mask] = d
            P = torch.zeros(h, wd, 3, device="cuda"); P[mask] = k
            d = (masked_blur(P, mask, s) * D / masked_blur(D, mask, s).clamp(min=1e-4))[mask].clamp(0, 1)
        bc = c.clone()  # outside the UV islands: the prior (keeps its padding)
        bc[mask] = to_srgb((wm * d + (1 - wm) * k).clamp(0, 1))
        out[material] = bc.cpu().numpy()
    return out, float(w.mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prior", required=True, help="prediction folder with the prior base color per input")
    parser.add_argument("--output", required=True)
    parser.add_argument("--shadow", type=float, default=0.3, help="shading (relative to the median) below which the prior takes over")
    parser.add_argument("--split", type=float, default=4.0, help="Gaussian sigma in texels at 1024 px; 0 = off")
    args = parser.parse_args()

    for meta_path in sorted(Path(args.prior).glob("*/meta.json")):
        name = meta_path.parent.name
        out = Path(args.output) / name
        if (out / "meta.json").exists():
            continue
        t0 = time.time()
        meta = json.loads(meta_path.read_text())
        prior = Glb(str(meta_path.parent / PREDICTION_FILE))
        glb = Glb(meta["input"])
        maps, wmean = delight(glb, prior, args.shadow, args.split)
        for material, bc in maps.items():
            h, w = bc.shape[:2]
            rm = {k: np.full((h, w), INPUT_AS_ALBEDO_CONSTANTS[k], np.float32) for k in ("roughness", "metallic")}
            glb.set_pbr_textures(material, *to_gltf_images({"base_color": bc, **rm}))
        os.makedirs(out, exist_ok=True)
        glb.save(str(out / PREDICTION_FILE))
        (out / "meta.json").write_text(json.dumps({
            "input": meta["input"], "method": "delight", "prior": str(meta_path.parent), "shadow": args.shadow,
            "split": args.split, "transfer": "srgb", "dirs": VIS_DIRS, "division_weight_mean": round(wmean, 4),
            "time_s": round(time.time() - t0, 1)}, indent=2))
        print(f"{name[:8]}…{name.split('__')[-1][:20]}: division weight {wmean:.2f}, {time.time() - t0:.0f} s", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
