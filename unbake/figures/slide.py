"""
One-row relighting comparison for slides: the ground truth and the given GLBs (same geometry / UVs) rendered as
in evaluate_relit.py (TRELLIS.2 PBR renderer, held-out view and env map), cropped to the object, on white, with a
label above each tile. One PNG (and PDF) per evaluation env map.

    python -m unbake.figures.slide --gt examples/cauldron_pbr.glb \
        --glb "Input as\\nalbedo=examples/cauldron_diffuse.glb:const" "TRELLIS.2=<pred>.glb" "Ours=<pred>.glb" \
        --out experiments/cauldron_example/figure

A ":const" suffix renders the GLB with the input-as-albedo constants (roughness 0.5, metallic 0).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from unbake.figures.common import on_white, square_crop
from unbake.gltf import Glb
from unbake.predictions import INPUT_AS_ALBEDO_CONSTANTS
from unbake.render import (ENV_MAP_MEAN_LUMINANCE, EVAL_ENV_MAPS, NUM_VIEWS, held_out_camera, load_envmap,
                           render_mesh, render_relit)
from unbake.uv import TrellisFrame


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gt", required=True)
    ap.add_argument("--gt-label", default="Ground truth")
    ap.add_argument("--glb", nargs="+", required=True, help='"label=path[:const]", in column order after the ground truth')
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", type=int, default=1, help=f"held-out view, 0..{NUM_VIEWS - 1}")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--tile", type=float, default=2.0, help="tile size in inches")
    ap.add_argument("--rerender", action="store_true", help="ignore the cached renders (after changing --glb)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    gt = Glb(args.gt)
    cols = [(args.gt_label.replace("\\n", "\n"), gt, None)]
    for spec in args.glb:
        label, path = spec.split("=", 1)
        const = path.endswith(":const")
        cols.append((label.replace("\\n", "\n"), Glb(path[:-6] if const else path), INPUT_AS_ALBEDO_CONSTANTS if const else None))
    frame = TrellisFrame.of(gt)  # same placement for all
    envs = {os.path.basename(p)[:-4]: load_envmap(p, ENV_MAP_MEAN_LUMINANCE) for p in EVAL_ENV_MAPS}
    cam, _ = held_out_camera(args.view)

    cache = os.path.join(args.out, f"tiles_view{args.view}_{args.res}.npz")  # renders, to redo the layout without GPU
    if os.path.exists(cache) and not args.rerender:
        z = np.load(cache)
        tiles = [(label, {e: z[f"{i}_{e}"] for e in envs}, z[f"{i}_alpha"]) for i, (label, _, _) in enumerate(cols)]
    else:
        tiles = []
        for label, glb, const in cols:
            r, m = render_relit(render_mesh(glb, frame, const), envs, cam, args.res, seed=args.view)
            tiles.append((label, {e: r[e][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() for e in envs},
                          m[0].clamp(0, 1).cpu().numpy()))
        np.savez_compressed(cache, **{f"{i}_{e}": t[1][e] for i, t in enumerate(tiles) for e in envs},
                            **{f"{i}_alpha": t[2] for i, t in enumerate(tiles)})
    crop = square_crop([a for _, _, a in tiles], args.res, margin=0.03)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 13})
    for env in envs:
        fig, axes = plt.subplots(1, len(tiles), figsize=(args.tile * len(tiles), args.tile + 0.75),
                                 gridspec_kw={"wspace": 0.04})
        for ax, (label, imgs, alpha) in zip(axes, tiles):
            ax.imshow(on_white(imgs[env], alpha)[crop], interpolation="antialiased")
            ax.set_axis_off()
            ax.set_title(label, fontsize=13, pad=6)
        base = os.path.join(args.out, f"relit_{env}_view{args.view}")
        fig.savefig(base + ".png", dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
        fig.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.03, facecolor="white")
        plt.close(fig)
        print(f"-> {base}.png / .pdf")


if __name__ == "__main__":
    main()
