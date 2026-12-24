"""
Material maps in image space: base color, roughness and metallic of the input, the ground truth and every method,
rendered (unshaded) from one held-out view with the evaluation cameras. Rows: base color, roughness, metallic.
Columns: input (baked texture, base color only) | ground truth | methods. Roughness and metallic are grayscale
(black = 0, white = 1), on a white background. Under each method tile: its MAE against the ground truth on the
object pixels of that view (best per row in bold).

    python -m unbake.figures.materials --set objaverse=data/objaverse,output/predictions --input objaverse:85e39950 \
        --out docs/figures/materials.pdf

Inputs and sets: see unbake/figures/common.py.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from unbake.figures.common import (add_set_args, clean_axes, find_input, on_white, parse_sets, save, separator,
                                   square_crop, style, column_title)
from unbake.gltf import Glb
from unbake.render import NUM_VIEWS, held_out_cameras, render_materials
from unbake.uv import TrellisFrame

ROWS = [("base_color", "Base color"), ("roughness", "Roughness"), ("metallic", "Metallic")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_set_args(ap)
    ap.add_argument("--input", required=True, help="<set>:<item prefix>[:<lighting index>]")
    ap.add_argument("--view", type=int, default=1, help=f"held-out view, 0..{NUM_VIEWS - 1}")
    ap.add_argument("--render-res", type=int, default=1024)
    ap.add_argument("--width", type=float, default=5.5, help="figure width in inches")
    ap.add_argument("--out", default="docs/figures/materials.pdf", help="also written as .png")
    args = ap.parse_args()

    inp = find_input(parse_sets(args), args.input)
    gt, baked = inp.item.ground_truth(), inp.lighting.baked()
    columns = []  # (title, glb, constants)
    for method in args.methods:
        path, constants = inp.prediction(method)
        columns.append((column_title(method), Glb(path), constants))
    source = inp.key

    frame = TrellisFrame.of(gt)
    extr, intr = held_out_cameras(NUM_VIEWS)
    e, i, res = extr[args.view], intr[args.view], args.render_res
    ref, ref_mask = render_materials(gt, frame, e, i, res)
    inp, inp_mask = render_materials(baked, frame, e, i, res)
    tiles = [("Input\n(baked)", {"base_color": inp["base_color"]}, inp_mask, None), ("Ground\ntruth", ref, ref_mask, None)]
    for title, glb, constants in columns:
        maps, mask = render_materials(glb, frame, e, i, res, constants)
        valid = (mask > 0.99) & (ref_mask > 0.99)
        err = {ch: float(np.abs(maps[ch][valid] - ref[ch][valid]).mean()) for ch, _ in ROWS}
        tiles.append((title, maps, mask, err))

    crop = square_crop([m for _, _, m, _ in tiles], res)

    n_cols = len(tiles)
    style()
    tile = (args.width - 0.35) / n_cols
    fig, axes = plt.subplots(len(ROWS), n_cols, figsize=(args.width, (tile + 0.13) * len(ROWS) + 0.3),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.16}, squeeze=False)
    for r, (channel, label) in enumerate(ROWS):
        best = min(err[channel] for _, _, _, err in tiles if err is not None)
        for c, (title, maps, mask, err) in enumerate(tiles):
            ax = axes[r, c]
            clean_axes(ax)
            if r == 0:
                ax.set_title(title, fontsize=7, pad=4)
            if c == 0:
                ax.set_ylabel(label, fontsize=8, labelpad=4)
            if c == 1:  # separate the references from the methods
                separator(ax)
            if channel not in maps:
                ax.text(0.5, 0.5, "n/a", ha="center", va="center", fontsize=8, color="0.5", transform=ax.transAxes)
                continue
            ax.imshow(on_white(maps[channel], mask)[crop], interpolation="antialiased")
            if err is not None:
                ax.set_xlabel(f"{err[channel]:.3f}", fontsize=7, labelpad=1,
                              fontweight="bold" if err[channel] == best else "normal")
    png = save(fig, args.out)
    print(f"{source}: {n_cols - 2} methods, view {args.view} -> {args.out}, {png}")
    for title, _, _, err in tiles[2:]:
        print(f"  {title.replace(chr(10), ' '):34s} " + "  ".join(f"{ch} {err[ch]:.3f}" for ch, _ in ROWS))


if __name__ == "__main__":
    main()
