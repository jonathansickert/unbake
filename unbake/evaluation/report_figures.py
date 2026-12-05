"""Figures for the report from an evaluation folder (evaluate_uv / evaluate_relit / diagnostics outputs).

  per_object.png   base color MAE and relit SSIM per object (mean over its lightings), two methods side by side
  brightness.png   predicted vs. true mean base color per input (log axes), from diagnostics.json
  examples.png     unlit base color of selected inputs: baked input, method A, method B, ground truth (--examples)

    python -m unbake.evaluation.report_figures --data data --eval output/eval --predictions output/predictions \
        --methods "TRELLIS.2 (unguided, 1024)" guided_nu_delight --out output/figures [--examples inputs.txt]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

COLORS = ("#1f3a5f", "#d9692b")


def per_object(records, method, value):
    out = {}
    for r in records:
        if r["method"] == method:
            out.setdefault(r["item"], []).append(value(r))
    return {k: float(np.mean(v)) for k, v in out.items()}


def plot_per_object(eval_dir, methods, labels, path):
    uv = json.load(open(os.path.join(eval_dir, "metrics_uv.json")))["records"]
    relit_path = os.path.join(eval_dir, "metrics_relit.json")
    panels = [("base color MAE ↓", uv, lambda r: r["uv"]["base_color"]["MAE"], None)]
    if os.path.isfile(relit_path):
        rl = json.load(open(relit_path))["records"]
        panels.append(("relit SSIM ↑", rl, lambda r: np.mean([e["SSIM"] for e in r["relit"].values()]), (0.3, 1.0)))
    ref = per_object(uv, methods[0], panels[0][2])
    items = sorted(ref, key=ref.get)
    x, w = np.arange(len(items)), 0.4
    fig, axs = plt.subplots(len(panels), 1, figsize=(14, 3.1 * len(panels)), dpi=200, sharex=True, squeeze=False)
    for ax, (ylabel, recs, value, ylim) in zip(axs[:, 0], panels):
        for j, (m, lab) in enumerate(zip(methods, labels)):
            v = per_object(recs, m, value)
            ax.bar(x + (j - 0.5) * w, [v.get(i, np.nan) for i in items], w, color=COLORS[j], label=lab)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0, 0].legend(frameon=False, fontsize=12, loc="upper left", ncol=2)
    axs[-1, 0].set_xticks(x)
    axs[-1, 0].set_xticklabels([str(k + 1) for k in x], fontsize=10)
    axs[-1, 0].set_xlabel("object (sorted by the first method's base color error)")
    fig.tight_layout()
    fig.savefig(path)


def plot_brightness(eval_dir, methods, labels, path):
    si = json.load(open(os.path.join(eval_dir, "diagnostics.json")))["scale_invariant"]
    fig, ax = plt.subplots(figsize=(6, 5), dpi=200)
    lo, hi = 1.0, 0.0
    for j, (m, lab) in enumerate(zip(methods, labels)):
        rows = [v for k, v in si.items() if k.split("|")[0] == m]
        g = np.array([v["gt_brightness"] for v in rows])
        p = g * np.exp([v["log_brightness_ratio"] for v in rows])
        ax.scatter(g, p, s=14, alpha=0.6, color=COLORS[j], label=lab, edgecolors="none")
        lo, hi = min(lo, g.min(), p.min()), max(hi, g.max(), p.max())
    lim = [lo * 0.9, hi * 1.1]
    ax.plot(lim, lim, "--", color="#1a1a1a", lw=1, label="y = x")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5])); a.set_minor_locator(NullLocator())
        a.set_major_formatter(FormatStrFormatter("%g"))
    ax.set_xlabel("true mean base color (per input)"); ax.set_ylabel("predicted mean base color")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=12, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)


def plot_examples(data, predictions, methods, names, path, size=300):
    """Unlit base color: baked input, method A, method B, ground truth; one row per input, cropped to the object."""
    from PIL import Image

    from unbake.gltf_io import Glb
    from unbake.reference import render_unlit
    from unbake.uv_bake import TrellisFrame

    rows = []
    for n in names:
        item, lighting = n.split("__")
        base = os.path.join(data, item)
        paths = [os.path.join(base, f"{lighting}.glb")] + \
                [os.path.join(predictions, m, n, "textured.glb") for m in methods] + [os.path.join(base, "pbr.glb")]
        g0 = Glb(paths[0])
        frame = TrellisFrame(np.concatenate([p.positions for p in g0.world_primitives()]))
        ims = [np.asarray(render_unlit(Glb(p), frame).convert("RGB")) for p in paths]
        mask = np.any(np.stack([im.max(-1) > 12 for im in ims]), 0)
        ys, xs = np.where(mask)
        s = max(ys.max() - ys.min(), xs.max() - xs.min()) + 16
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        y0, x0 = max(cy - s // 2, 0), max(cx - s // 2, 0)
        crops = [Image.fromarray(im[y0:y0 + s, x0:x0 + s]).resize((size, size), Image.LANCZOS) for im in ims]
        row = Image.new("RGB", (4 * size + 3 * 12, size), (253, 253, 252))
        for j, c in enumerate(crops):
            row.paste(c, (j * (size + 12), 0))
        rows.append(row)
    out = Image.new("RGB", (rows[0].width, len(rows) * (size + 12) - 12), (253, 253, 252))
    for i, r in enumerate(rows):
        out.paste(r, (0, i * (size + 12)))
    out.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="data")
    ap.add_argument("--eval", required=True, help="folder with metrics_uv.json (+ metrics_relit.json, diagnostics.json)")
    ap.add_argument("--predictions", default=None, help="folder with one subfolder per method (for --examples)")
    ap.add_argument("--methods", nargs=2, required=True, help="method names as in the metrics files")
    ap.add_argument("--labels", nargs=2, default=None)
    ap.add_argument("--examples", default=None, help="file with input names (<item id>__<lighting>), one per line")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    labels = args.labels or args.methods
    os.makedirs(args.out, exist_ok=True)
    plt.rcParams.update({"font.size": 14})
    plot_per_object(args.eval, args.methods, labels, os.path.join(args.out, "per_object.png"))
    if os.path.isfile(os.path.join(args.eval, "diagnostics.json")):
        plot_brightness(args.eval, args.methods, labels, os.path.join(args.out, "brightness.png"))
    if args.examples:
        names = [l.strip() for l in open(args.examples) if l.strip()]
        plot_examples(args.data, args.predictions, args.methods, names, os.path.join(args.out, "examples.png"))
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
