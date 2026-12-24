"""
UV-map figure: the material maps of one asset side by side, as evaluated by evaluate_uv.py. Rows: base color,
roughness, metallic. Columns: the input (its baked texture) | ground truth | every method. All maps are shown in the
ground truth's UV layout (predictions share it; unbake.materials.match_materials checks this). Roughness and
metallic are grayscale (black = 0, white = 1); texels outside the UV islands are pale blue, so they are not confused
with 1. Uses the item's material that covers the largest surface area.

    python -m unbake.figures.uv_maps --set objaverse=data/objaverse,output/predictions --input objaverse:85e39950 \
        --out docs/figures/uv_maps.pdf

Inputs and sets: see unbake/figures/common.py.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from unbake.figures.common import add_set_args, find_input, parse_sets, save, style, column_title
from unbake.gltf import Glb
from unbake.materials import match_materials, material_maps, texture_size
from unbake.uv import uv_surface_weights

ROWS = [("base_color", "Base color"), ("roughness", "Roughness"), ("metallic", "Metallic")]
BACKGROUND = np.array([0.72, 0.83, 0.97])  # outside the UV islands: pale blue, outside the grayscale range


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_set_args(ap)
    ap.add_argument("--input", required=True, help="<set>:<item prefix>[:<lighting index>]")
    ap.add_argument("--width", type=float, default=5.5, help="figure width in inches (text width of the paper)")
    ap.add_argument("--out", default="docs/figures/uv_maps.pdf", help="also written as .png next to it")
    args = ap.parse_args()

    inp = find_input(parse_sets(args), args.input)
    gt = inp.item.ground_truth()

    # the ground-truth material covering the largest surface area, at its texture size
    prims = gt.world_primitives()
    candidates = []
    for material in sorted({p.material for p in prims if p.material is not None}):
        size = texture_size(gt, material)
        weights = uv_surface_weights([p for p in prims if p.material == material], size)
        candidates.append((weights.sum(), material, size, weights > 0))
    _, material, size, mask = max(candidates, key=lambda c: c[0])
    ys, xs = np.nonzero(mask)
    crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))  # bounding box of the UV islands

    def maps_of(glb, constants=None):
        return material_maps(glb, match_materials(gt, glb)[material], size, constants)

    baked = inp.lighting.baked()
    columns = [("Input\n(baked)", {"base_color": maps_of(baked)["base_color"]}), ("Ground\ntruth", maps_of(gt))]
    for method in args.methods:
        path, constants = inp.prediction(method)
        columns.append((column_title(method), maps_of(Glb(path), constants)))

    n_cols = len(columns)
    style()
    tile = (args.width - 0.35) / n_cols  # room for the row labels
    fig = plt.figure(figsize=(args.width, tile * len(ROWS) * crop_aspect(crop) + 0.35))
    grid = fig.add_gridspec(len(ROWS), n_cols, wspace=0.04, hspace=0.04)
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(n_cols)] for r in range(len(ROWS))])
    for r, (channel, label) in enumerate(ROWS):
        for c, (title, maps) in enumerate(columns):
            ax = axes[r, c]
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=7, pad=4)
            if c == 0:
                ax.set_ylabel(label, fontsize=8, labelpad=4)
            if channel not in maps:  # the input has no roughness / metallic
                ax.text(0.5, 0.5, "n/a", ha="center", va="center", fontsize=8, color="0.5", transform=ax.transAxes)
                continue
            img = np.clip(maps[channel], 0, 1)
            if img.ndim == 2:  # roughness / metallic: grayscale
                img = np.repeat(img[..., None], 3, -1)
            ax.imshow(np.where(mask[..., None], img, BACKGROUND)[crop], interpolation="antialiased")
            ax.spines["left"].set_visible(c == 1), ax.spines["left"].set_color("0.6")  # outline the reference
            for s in ("left", "right", "top", "bottom"):
                ax.spines[s].set_visible(True), ax.spines[s].set_linewidth(0.4), ax.spines[s].set_color("0.75")

    png = save(fig, args.out)
    print(f"{inp.key}, material {material} at {size[0]}x{size[1]}, "
          f"{n_cols - 2} methods -> {args.out}, {png}")


def crop_aspect(crop):
    """height / width of the cropped atlas."""
    return (crop[0].stop - crop[0].start) / (crop[1].stop - crop[1].start)


if __name__ == "__main__":
    main()
