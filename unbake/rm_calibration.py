"""Calibration of predicted roughness / metallic, chosen leave one object out (no new sampling).

Metallic: a hard metal / non-metal decision, m = 1 if m_pred > tau else 0 (under MAE a grey value is never optimal
when the true value is 0 or 1). Roughness: shrinkage towards a centre, r = c + alpha * (r_pred - c). For every input,
the area-weighted MAE of each parameter value is accumulated once; then, per held-out object, the parameter with the
lowest pooled MAE on the other objects is applied to it. Prints the leave-one-object-out MAE against the prediction
as is and against the constants (roughness 0.5, metallic 0), and writes the per-object choices to --output.

    python -m unbake.rm_calibration --data data --predictions <run dir with <item>__<lighting>/textured.glb> --output rm.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from unbake.evaluation.metrics import match_materials, material_maps
from unbake.gltf_io import Glb
from unbake.uv_bake import uv_surface_weights

TAUS = np.round(np.arange(0.05, 1.0, 0.05), 2)
ALPHAS = np.round(np.arange(0.0, 1.01, 0.1), 2)
CENTRES = np.array([0.3, 0.4, 0.5, 0.6, 0.7])


def sums(gt: Glb, pred: Glb):
    """Weighted absolute-error sums for every parameter value, and the total weight."""
    met = np.zeros(len(TAUS)); met_soft = met_zero = 0.0
    rough = np.zeros((len(CENTRES), len(ALPHAS))); rough_const = 0.0
    wsum = 0.0
    prims = gt.world_primitives()
    for material, pm in match_materials(gt, pred).items():
        img = gt.material_base_color_image(material)
        size = gt.image(img).size if img is not None else (1024, 1024)
        w = uv_surface_weights([p for p in prims if p.material == material], size)
        m = w > 0
        w = w[m]
        g, p = material_maps(gt, material, size), material_maps(pred, pm, size)
        gm, pmet = g["metallic"][m], p["metallic"][m]
        gr, prough = g["roughness"][m], p["roughness"][m]
        met += np.array([(w * np.abs((pmet > t) - gm)).sum() for t in TAUS])
        met_soft += (w * np.abs(pmet - gm)).sum(); met_zero += (w * np.abs(gm)).sum()
        for i, c in enumerate(CENTRES):
            rough[i] += np.array([(w * np.abs(c + a * (prough - c) - gr)).sum() for a in ALPHAS])
        rough_const += (w * np.abs(0.5 - gr)).sum()
        wsum += w.sum()
    return dict(met=met, met_soft=met_soft, met_zero=met_zero, rough=rough, rough_const=rough_const, w=wsum)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--data", default="data", help="dataset root (ground truth: <data>/<item id>/pbr.glb)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    cache = Path(args.output).with_suffix(".sums.npz")
    rows = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        rows = z["rows"].item()
    for fp in sorted(Path(args.predictions).glob("*/textured.glb")):
        name = fp.parent.name
        if name in rows:
            continue
        gt = Glb(str(Path(args.data) / name.split("__")[0] / "pbr.glb"))
        rows[name] = sums(gt, Glb(str(fp)))
        if len(rows) % 20 == 0:
            np.savez(cache, rows=np.array(rows, dtype=object)); print(f"{len(rows)} inputs", flush=True)
    np.savez(cache, rows=np.array(rows, dtype=object))

    obj = lambda n: n.split("__")[0]
    objects = sorted({obj(n) for n in rows})
    mae = lambda key, ns: sum(rows[n][key] for n in ns) / sum(rows[n]["w"] for n in ns)
    out, res = {}, {k: [] for k in ("met_loo", "met_soft", "met_zero", "rough_loo", "rough_pred", "rough_const")}
    for o in objects:
        test = [n for n in rows if obj(n) == o]; train = [n for n in rows if obj(n) != o]
        ti = int(np.argmin(mae("met", train)))
        ci, ai = np.unravel_index(np.argmin(mae("rough", train)), (len(CENTRES), len(ALPHAS)))
        out[o] = {"tau": float(TAUS[ti]), "centre": float(CENTRES[ci]), "alpha": float(ALPHAS[ai])}
        for n in test:  # per input, as the evaluation averages over inputs
            w = rows[n]["w"]
            res["met_loo"].append(rows[n]["met"][ti] / w); res["met_soft"].append(rows[n]["met_soft"] / w)
            res["met_zero"].append(rows[n]["met_zero"] / w)
            res["rough_loo"].append(rows[n]["rough"][ci, ai] / w)
            res["rough_pred"].append(rows[n]["rough"][list(CENTRES).index(0.5), -1] / w)
            res["rough_const"].append(rows[n]["rough_const"] / w)
    summary = {k: float(np.mean(v)) for k, v in res.items()}
    Path(args.output).write_text(json.dumps({"summary": summary, "per_object": out}, indent=2))
    print(f"{len(rows)} inputs, {len(objects)} objects (leave one object out)")
    print(f"metallic : prediction {summary['met_soft']:.4f}  constant 0 {summary['met_zero']:.4f}  "
          f"thresholded {summary['met_loo']:.4f}")
    print(f"roughness: prediction {summary['rough_pred']:.4f}  constant 0.5 {summary['rough_const']:.4f}  "
          f"shrunk {summary['rough_loo']:.4f}")
    print("chosen tau:", sorted({v['tau'] for v in out.values()}), " centre / alpha:",
          sorted({(v['centre'], v['alpha']) for v in out.values()}))


if __name__ == "__main__":
    main()
