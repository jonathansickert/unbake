"""
Qualitative comparison: one row per input, relit under a held-out env map from a held-out view, rendered as in
evaluate_relit.py (same seeded renderer, cameras and env maps, smooth normals), on white and cropped to the object.
Columns: baked input (unlit) | the methods | ground truth. Tiles are cached in <out>_tiles.npz (redo the layout
without a GPU; --rerender to render again).

    python -m unbake.figures.qualitative --out docs/figures/qualitative.pdf \
        --set objaverse=data/objaverse,output/predictions --set dtc=data/dtc,output/dtc/predictions \
        --rows objaverse:85e39950 objaverse:733b4416 dtc:Shaver_B0CRDZ7HD3_OceanBlue

Rows and sets: see unbake/figures/common.py. --labels names the row labels per set (default: the set names).
"""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from unbake.figures.common import (add_set_args, clean_axes, find_input, on_white, parse_sets, save, separator,
                                   square_crop, style, column_title)


def render_rows(inputs, methods, env, view, res):
    import torch
    from unbake.gltf import Glb
    from unbake.render import (ENV_MAP_MEAN_LUMINANCE, EVAL_ENV_MAPS, held_out_camera, load_envmap, render_mesh,
                               render_relit, render_unlit)
    from unbake.uv import TrellisFrame

    env_name = os.path.basename(EVAL_ENV_MAPS[env])[:-4]
    envs = {env_name: load_envmap(EVAL_ENV_MAPS[env], ENV_MAP_MEAN_LUMINANCE)}
    camera, (yaw, pitch) = held_out_camera(view)
    out = {}
    with torch.no_grad():
        for inp in inputs:
            gt = inp.item.ground_truth()
            frame = TrellisFrame.of(gt)

            def relit(glb, constants=None):  # same seed per view as evaluate_relit.py
                r, m = render_relit(render_mesh(glb, frame, constants), envs, camera, res, seed=view)
                return r[env_name][0].clamp(0, 1).permute(1, 2, 0).cpu().numpy(), m[0].cpu().numpy()

            unlit = np.asarray(render_unlit(inp.lighting.baked(), frame, yaw, pitch, resolution=res), np.float32) / 255
            tiles = {"Input\n(baked)": (unlit[..., :3], unlit[..., 3])}
            for method in methods:
                path, constants = inp.prediction(method)
                tiles[column_title(method)] = relit(Glb(path), constants)
            tiles["Ground\ntruth"] = relit(gt)
            out[inp.key] = {t: (np.round(rgb * 255).astype(np.uint8), np.round(a * 255).astype(np.uint8))
                            for t, (rgb, a) in tiles.items()}  # 8 bit keeps the cache small
            print(f"rendered {inp.key}", flush=True)
    return out, env_name


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_set_args(ap)
    ap.add_argument("--rows", nargs="+", required=True, help="<set>:<item prefix>[:<lighting index>], one row each")
    ap.add_argument("--labels", nargs="*", default=None, help="NAME=label: row label of a set (default: its name)")
    ap.add_argument("--env", type=int, default=1, help="index of the eval env map in env_maps/eval/ (sorted)")
    ap.add_argument("--view", type=int, default=1, help="held-out view, 0..7")
    ap.add_argument("--render-res", type=int, default=1024)
    ap.add_argument("--width", type=float, default=5.5, help="figure width in inches (text width)")
    ap.add_argument("--rerender", action="store_true")
    ap.add_argument("--out", default="docs/figures/qualitative.pdf", help="also written as .png next to it")
    args = ap.parse_args()

    sets = parse_sets(args)
    inputs = [find_input(sets, s) for s in args.rows]
    labels = dict(l.split("=", 1) for l in args.labels or [])
    cache = Path(os.path.splitext(args.out)[0] + "_tiles.npz")
    tiles, meta = {}, {}
    settings = {"env": args.env, "view": args.view, "res": args.render_res, "methods": args.methods}
    if cache.is_file() and not args.rerender:
        z = np.load(cache, allow_pickle=True)
        meta = z["meta"].item()
        if all(meta.get(k) == v for k, v in settings.items()):
            tiles = z["tiles"].item()
    todo = [i for i in inputs if i.key not in tiles]
    if todo:
        new, env_name = render_rows(todo, args.methods, args.env, args.view, args.render_res)
        tiles.update(new)
        meta = {**settings, "env_name": env_name}
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, tiles=np.array(tiles, dtype=object), meta=np.array(meta, dtype=object))

    grid = []
    for inp in inputs:
        row = {t: (rgb / 255.0, a / 255.0) for t, (rgb, a) in tiles[inp.key].items()}
        crop = square_crop([a for _, a in row.values()], next(iter(row.values()))[1].shape[0])
        grid.append([(t, on_white(rgb, a)[crop]) for t, (rgb, a) in row.items()])

    n_rows, n_cols = len(grid), len(grid[0])
    style()
    tile = args.width / n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(args.width, tile * n_rows + 0.3),
                             gridspec_kw={"wspace": 0.03, "hspace": 0.03}, squeeze=False)
    for r, row in enumerate(grid):
        for c, (t, img) in enumerate(row):
            ax = axes[r, c]
            ax.imshow(img, interpolation="antialiased")
            clean_axes(ax)
            if c in (0, n_cols - 2):  # separate input and ground truth from the methods
                separator(ax)
            if r == 0:
                ax.set_title(t, fontsize=7, pad=4)
            if c == 0 and len(sets) > 1:
                ax.set_ylabel(labels.get(inputs[r].set, inputs[r].set), fontsize=7, labelpad=2)
    png = save(fig, args.out, png_dpi=300)
    with open(os.path.splitext(args.out)[0] + "_rows.json", "w") as f:
        json.dump({"rows": [i.key for i in inputs], "env": meta.get("env_name"), "view": args.view}, f, indent=1)
    print(f"{n_rows} rows x {n_cols} columns, env {meta.get('env_name')}, view {args.view} -> {args.out}, {png}")


if __name__ == "__main__":
    main()
