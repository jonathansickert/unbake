"""
Diagnostics of base color errors and per-object statistics, from the UV evaluation.

  * Scale-invariant base color MAE: the prediction is scaled before the MAE by the area-weighted least-squares
    factor against the ground truth, either one factor for all channels (si1) or one per channel (si3). The rebake
    model cannot fix brightness or tint (the lighting is refit), so MAE - si3 MAE is the part of the error from
    the overall brightness and tint and si3 MAE the part from shading left in the albedo and wrong details.
    Also the log ratio of predicted to true mean brightness.
  * Per object (the lightings of an item averaged, n = objects): the difference of every method to a
    reference method, with a 95% bootstrap interval over objects, the exact Wilcoxon signed-rank p-value and the
    number of objects where the method is better.
"""
import numpy as np

from unbake.gltf import Glb
from unbake.materials import match_materials, material_maps
from unbake.uv import uv_surface_weights


def scale_invariant(gt: Glb, pred: Glb, constants=None) -> dict:
    gts, preds, ws = [], [], []
    gt_prims = gt.world_primitives()
    for material, pred_material in match_materials(gt, pred).items():
        group = [p for p in gt_prims if p.material == material]
        img = gt.material_base_color_image(material)
        size = gt.image(img).size if img is not None else (1024, 1024)
        w = uv_surface_weights(group, size)
        m = w > 0
        gts.append(material_maps(gt, material, size)["base_color"][m])
        preds.append(material_maps(pred, pred_material, size, constants)["base_color"][m])
        ws.append(w[m])
    g, p, w = np.concatenate(gts), np.concatenate(preds), np.concatenate(ws)[:, None]
    mae = lambda x: float((np.abs(x - g) * w).sum() / (w.sum() * 3))
    s1 = (w * g * p).sum() / max((w * p * p).sum(), 1e-12)
    s3 = (w * g * p).sum(0) / np.maximum((w * p * p).sum(0), 1e-12)
    mean_g, mean_p = (w * g).sum() / w.sum() / 3, (w * p).sum() / w.sum() / 3
    return {"MAE": mae(p), "si1_MAE": mae(np.clip(s1 * p, 0, 1)), "si3_MAE": mae(np.clip(s3 * p, 0, 1)),
            "log_brightness_ratio": float(np.log(max(mean_p, 1e-6) / max(mean_g, 1e-6))),
            "gt_brightness": float(mean_g)}


def per_object(records, key):
    """{method: {item: mean over its lightings}} for a function key(record) -> float."""
    out = {}
    for r in records:
        out.setdefault(r["method"], {}).setdefault(r["item"], []).append(key(r))
    return {m: {i: float(np.mean(v)) for i, v in d.items()} for m, d in out.items()}


def paired(per_obj, method, reference, lower_better=True, boot=10000, seed=0):
    from scipy.stats import wilcoxon
    items = sorted(set(per_obj[method]) & set(per_obj[reference]))
    d = np.array([per_obj[method][i] - per_obj[reference][i] for i in items])
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (boot, len(d)))].mean(1)
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    wins = int((d < 0).sum() if lower_better else (d > 0).sum())
    return {"n": len(d), "diff": float(d.mean()), "ci": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "p": p, "wins": wins}
