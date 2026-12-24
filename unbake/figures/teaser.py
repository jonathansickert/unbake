"""
Teaser figure for the front page: one row per (hand-picked) input. Baked input (its texture, unshaded) -> UnBake's
base color, roughness and metallic (unshaded) -> the prediction relit under each held-out env map (env_maps/eval/),
with a chrome and a matte ball under that env map above its column. Rendered from one held-out view of the
evaluation cameras with the evaluation renderer. Renders are cached per input in --out (redo the layout without a
GPU).

    python -m unbake.figures.teaser --out docs/figures/teaser \
        --set objaverse=data/objaverse,output/predictions --set dtc=data/dtc,output/dtc/predictions \
        --inputs dtc:TeaPot_B0BZ3CYTK6_PinkLines_TU:2 objaverse:f031ba18

Inputs and sets: see unbake/figures/common.py; --views gives a held-out view per input (default 1).
"""
import argparse
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from unbake.figures.common import OURS, add_set_args, find_input, on_white, parse_sets

matplotlib.use("Agg")
ENV_TITLES = {"ferndale_studio_04_2k": "Studio", "horn-koppe_spring_2k": "Outdoor", "rogland_clear_night_2k": "Night"}


def render_input(inp, view, res):
    import torch
    from unbake.gltf import Glb
    from unbake.render import (ENV_MAP_MEAN_LUMINANCE, EVAL_ENV_MAPS, NUM_VIEWS, held_out_cameras, load_envmap,
                               render_materials, render_mesh, render_relit)
    from unbake.uv import TrellisFrame

    gt, baked = inp.item.ground_truth(), inp.lighting.baked()
    pred = Glb(inp.prediction(OURS)[0])
    frame = TrellisFrame.of(gt)  # as in the evaluation
    extr, intr = held_out_cameras(NUM_VIEWS)
    e, i = extr[view], intr[view]
    with torch.no_grad():
        inp, inp_mask = render_materials(baked, frame, e, i, res)
        maps, mask = render_materials(pred, frame, e, i, res)
        envs = {os.path.basename(p)[:-4]: load_envmap(p, ENV_MAP_MEAN_LUMINANCE) for p in EVAL_ENV_MAPS}
        r, m = render_relit(render_mesh(pred, frame), envs, ([e], [i]), res, seed=view)
    out = {"input": inp["base_color"], "input_mask": inp_mask, "base_color": maps["base_color"],
           "roughness": maps["roughness"], "metallic": maps["metallic"], "mask": mask,
           "relit_mask": m[0].clamp(0, 1).cpu().numpy()}
    for env in envs:
        out[f"relit_{env}"] = r[env][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return out


def render_gt(inp, view, res):
    """Ground-truth asset relit under every eval env map from held-out view `view` (as in the evaluation)."""
    import torch
    from unbake.render import (ENV_MAP_MEAN_LUMINANCE, EVAL_ENV_MAPS, NUM_VIEWS, held_out_cameras, load_envmap,
                               render_mesh, render_relit)
    from unbake.uv import TrellisFrame
    gt = inp.item.ground_truth()
    frame = TrellisFrame.of(gt)
    extr, intr = held_out_cameras(NUM_VIEWS)
    envs = {os.path.basename(p)[:-4]: load_envmap(p, ENV_MAP_MEAN_LUMINANCE) for p in EVAL_ENV_MAPS}
    with torch.no_grad():
        r, m = render_relit(render_mesh(gt, frame), envs, ([extr[view]], [intr[view]]), res, seed=view)
    out = {f"gt_{e}": r[e][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() for e in envs}
    out["gt_mask"] = m[0].clamp(0, 1).cpu().numpy()
    return out


def render_probes(envs, view, res=384):
    """Chrome and matte ball (metallic 1 / roughness 0.05 and white diffuse) under each eval env map, rendered with the
    evaluation renderer from held-out view `view`: exactly the lighting the objects in that column see.
    Returns {env: (chrome, matte)} and the ball mask."""
    import torch
    import trimesh
    from unbake.render import ENV_MAP_MEAN_LUMINANCE, EVAL_ENV_MAPS, NUM_VIEWS, held_out_cameras, load_envmap, render_relit
    from trellis2.representations.mesh import MeshWithPbrMaterial, PbrMaterial
    sphere = trimesh.creation.icosphere(subdivisions=6, radius=0.42)
    v = torch.tensor(sphere.vertices, dtype=torch.float32, device="cuda")
    f = torch.tensor(sphere.faces, dtype=torch.int32, device="cuda")
    extr, intr = held_out_cameras(NUM_VIEWS)
    loaded = {os.path.basename(p)[:-4]: load_envmap(p, ENV_MAP_MEAN_LUMINANCE) for p in EVAL_ENV_MAPS}
    out = {}
    for name, mat in (("chrome", PbrMaterial(base_color_factor=[0.95, 0.95, 0.95], metallic_factor=1.0, roughness_factor=0.05)),
                      ("matte", PbrMaterial(base_color_factor=[0.8, 0.8, 0.8], metallic_factor=0.0, roughness_factor=1.0))):
        mesh = MeshWithPbrMaterial(vertices=v, faces=f, material_ids=torch.zeros(len(f), dtype=torch.long, device="cuda"),
                                   uv_coords=torch.zeros(len(f), 3, 2, device="cuda"), materials=[mat.to("cuda")])
        mesh.vertex_normals = v / v.norm(dim=-1, keepdim=True)  # smooth sphere
        with torch.no_grad():
            r, m = render_relit(mesh, {e: loaded[e] for e in envs}, ([extr[view]], [intr[view]]), res, seed=view)
        for e in envs:
            out[f"{name}_{e}"] = r[e][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        out["probe_mask"] = m[0].clamp(0, 1).cpu().numpy()
    return out


def crop_box(masks, res, margin=0.015, aspect=(0.6, 1.1)):
    """Crop around the union of the masks; height / width clamped to `aspect` by widening the shorter side.
    Returns the crop and its height / width (the row height of the figure follows it)."""
    ys, xs = np.nonzero(np.max(masks, 0) > 0.01)
    mg = round(margin * res)
    y0, y1, x0, x1 = max(ys.min() - mg, 0), min(ys.max() + mg, res), max(xs.min() - mg, 0), min(xs.max() + mg, res)
    h, w = y1 - y0, x1 - x0
    a = float(np.clip(h / w, *aspect))
    h, w = max(h, round(w * a)), max(w, round(h / a))  # widen the shorter side to the clamped aspect
    h, w = min(h, res), min(w, res)
    y0 = int(np.clip((y0 + y1) // 2 - h // 2, 0, res - h))
    x0 = int(np.clip((x0 + x1) // 2 - w // 2, 0, res - w))
    return (slice(y0, y0 + h), slice(x0, x0 + w)), h / w


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_set_args(ap)
    ap.add_argument("--inputs", nargs="+", required=True, help="<set>:<item prefix>[:<lighting index>], one row each")
    ap.add_argument("--views", nargs="*", type=int, default=None, help="held-out view per input (default 1)")
    ap.add_argument("--envs", nargs="+", default=list(ENV_TITLES), help="eval env maps for the relit columns")
    ap.add_argument("--res", type=int, default=768)
    ap.add_argument("--width", type=float, default=7.0, help="figure width in inches")
    ap.add_argument("--out", required=True, help="folder for teaser.pdf / .png and the render cache")
    ap.add_argument("--name", default="teaser", help="file name of the figure in --out")
    ap.add_argument("--rerender", action="store_true")
    ap.add_argument("--row-envs", nargs="*", default=None, help="one eval env map per row (probes left of the row)")
    ap.add_argument("--gt", action="store_true", help="ground-truth relighting next to each relit column")
    ap.add_argument("--row-labels", action="store_true", help="letter each row (for picking candidates)")
    ap.add_argument("--labels", nargs="*", default=None, help="row labels with --row-labels (default A, B, ...)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    views = args.views or [1] * len(args.inputs)
    sets = parse_sets(args)

    rows = []
    for spec, view in zip(args.inputs, views):
        inp = find_input(sets, spec)
        item, lighting = inp.item.id, inp.lighting.name
        cache = os.path.join(args.out, f"{item}__{lighting}_v{view}_{args.res}_all_envs.npz")
        if os.path.exists(cache) and not args.rerender:
            rows.append(dict(np.load(cache)))
        else:
            r = render_input(inp, view, args.res)
            np.savez_compressed(cache, **{k: (np.round(v * 255).astype(np.uint8)) for k, v in r.items()})
            rows.append({k: np.round(v * 255).astype(np.uint8) for k, v in r.items()})
        if args.gt:
            gcache = os.path.join(args.out, f"{item}_v{view}_{args.res}_gt.npz")
            if not os.path.exists(gcache) or args.rerender:
                np.savez_compressed(gcache, **{k: np.round(v * 255).astype(np.uint8) for k, v in render_gt(inp, view, args.res).items()})
            rows[-1].update(dict(np.load(gcache)))
        print(f"{inp.set} {item[:28]} {lighting} view {view}", flush=True)
    rows = [{k: v.astype(np.float32) / 255 for k, v in r.items()} for r in rows]

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 8})
    if args.row_envs:
        args.envs = sorted(set(args.row_envs))
    relit = [(e, k) for e in args.envs for k in (("relit", "gt") if args.gt else ("relit",))]  # (env, kind) per column
    if args.row_envs:
        relit = [(None, k) for k in (("relit", "gt") if args.gt else ("relit",))]
    columns = ["Baked input", "Base color", "Roughness", "Metallic"] + \
              [("UnBake (ours)" if k == "relit" else "Ground truth") if args.gt else ENV_TITLES.get(e, e) for e, k in relit]
    n = len(columns)
    gap = 0.13  # space between the column groups (for the arrows)
    probe = 0.27 if not args.row_envs else 0.22  # diameter of the light-probe balls, inches
    left = probe + 0.05 if args.row_envs else 0  # probe column left of the rows
    tile = (args.width - left - 2 * gap) / n
    head = 0.46 + (probe if not args.row_envs else 0)  # group header, env-map thumbnails and column titles
    crops = [crop_box([row["input_mask"], row["mask"], row["relit_mask"]] + ([row["gt_mask"]] if args.gt else []),
                      row["mask"].shape[0]) for row in rows]
    heights = [tile * a for _, a in crops]
    fig = plt.figure(figsize=(args.width, sum(heights) + head))
    H = fig.get_figheight()
    top = 1 - head / H
    xs = [left + x for x in [0] + [tile * c + gap for c in range(1, 4)] + [tile * c + 2 * gap for c in range(4, n)]]
    for r, row in enumerate(rows):
        crop = crops[r][0]
        tiles = [on_white(row["input"], row["input_mask"])] + \
                [on_white(row[k] if row[k].ndim == 3 else np.repeat(row[k][..., None], 3, -1), row["mask"])
                 for k in ("base_color", "roughness", "metallic")] + \
                [on_white(row[f"{k}_{e or args.row_envs[r]}"], row[f"{k}_mask"]) for e, k in relit]
        for c, img in enumerate(tiles):
            y = top - sum(heights[:r + 1]) / H
            ax = fig.add_axes([xs[c] / args.width, y, tile / args.width * 0.995, heights[r] / H * 0.995])
            ax.imshow(img[crop], interpolation="antialiased", aspect="auto")
            if args.row_labels and c == 0:
                ax.text(0.02, 0.95, "ABCDEFGHIJKL"[r] if args.labels is None else args.labels[r], transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")
            ax.set_axis_off()
    # column titles on one line; above each relit column a chrome and a matte ball under its env map
    pcache = os.path.join(args.out, f"probes_v{views[0]}_{'_'.join(args.envs)}.npz")
    if not os.path.exists(pcache) or args.rerender:
        np.savez_compressed(pcache, **{k: np.round(v * 255).astype(np.uint8) for k, v in render_probes(args.envs, views[0]).items()})
    probes = {k: v.astype(np.float32) / 255 for k, v in np.load(pcache).items()}
    pm = probes["probe_mask"]
    pc = crop_box([pm], pm.shape[0], margin=0.01, aspect=(1, 1))[0]
    for c, title in enumerate(columns):
        fig.text((xs[c] + tile / 2) / args.width, top + 0.04 / H, title, ha="center", va="bottom", fontsize=8)
    per_env = 2 if args.gt else 1
    for r, env in enumerate(args.row_envs or []):  # chrome over matte ball, centered on the row
        yc = top - (sum(heights[:r]) + heights[r] / 2) / H
        for k, kind in enumerate(("chrome", "matte")):
            ax = fig.add_axes([0.01 / args.width, yc + ((0.5 - k) * (probe + 0.02) - probe / 2) / H, probe / args.width, probe / H])
            ax.imshow(on_white(probes[f"{kind}_{env}"], pm)[pc], interpolation="antialiased")
            ax.set_axis_off()
    for j, env in enumerate([] if args.row_envs else args.envs):  # probes centered over the env's column(s)
        cx = (xs[4 + j * per_env] + xs[4 + (j + 1) * per_env - 1] + tile) / 2
        for k, kind in enumerate(("chrome", "matte")):
            x = cx + (k - 1) * (probe + 0.03) + 0.015
            ax = fig.add_axes([x / args.width, top + 0.17 / H, probe / args.width, probe / H])
            ax.imshow(on_white(probes[f"{kind}_{env}"], pm)[pc], interpolation="antialiased")
            ax.set_axis_off()
    hy = top + ((0 if args.row_envs else probe) + 0.24) / H
    for x0, x1, label in ((xs[1], xs[3] + tile, "Recovered PBR materials"), (xs[4], xs[n - 1] + tile, "Relit under new lighting")):
        fig.text((x0 + x1) / 2 / args.width, hy, label, ha="center", va="bottom", fontsize=9, fontweight="bold")
        fig.add_artist(matplotlib.lines.Line2D([x0 / args.width + 0.005, x1 / args.width - 0.005], [hy - 0.004] * 2,
                                               color="0.4", lw=0.6))
    ymid = top - sum(heights) / H / 2
    for xa in (left + tile, left + 4 * tile + gap):
        fig.add_artist(matplotlib.patches.FancyArrowPatch(((xa + 0.015) / args.width, ymid), ((xa + gap - 0.015) / args.width, ymid),
                                                          arrowstyle="-|>", mutation_scale=10, color="0.3", lw=0.9))
    base = os.path.join(args.out, args.name)
    fig.savefig(base + ".pdf", dpi=600, facecolor="white")  # images resampled to 600 dpi, anti-aliased
    fig.savefig(base + ".png", dpi=250, facecolor="white")
    print(f"-> {base}.pdf / .png")


if __name__ == "__main__":
    main()
