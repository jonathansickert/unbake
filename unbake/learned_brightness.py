"""Learned brightness: predict how much brighter or darker (per channel) a prediction's base color should be,
leave one object out, and scale it accordingly.

The bakes are exposure-normalized, so the rebake loss cannot fix a base color's overall brightness and tint, and a
calibration from the prediction's own mean color does not help (unbake/calibrate.py). Here the regression also gets
image features of the baked input that carry semantics (what the object and its materials are): the DINOv3 CLS and
mean patch tokens of its conditioning render (cond.png), plus colour statistics of that render and the prediction's
mean base color. Target per input and channel: log(mean ground-truth base color / mean predicted base color), area
weighted. Ridge regression on standardized features, fitted on the other objects' inputs; the predicted factor
scales the base color texture (clipped to [0, 1]).

    python -m unbake.learned_brightness --data data --prior <predictions> --cond <run dir with <input>/cond.png> \
        --output <predictions_brightness> [--features colour]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np



def dino_features(paths, cache):
    """CLS + mean patch token of DINOv3 ViT-L for each image (cached), on the CPU if no GPU is free."""
    feats = dict(np.load(cache, allow_pickle=True)["f"].item()) if os.path.isfile(cache) else {}
    todo = [p for p in paths if p.parent.name not in feats]
    if todo:
        import torch
        from PIL import Image
        from transformers import AutoImageProcessor, AutoModel
        name = "facebook/dinov3-vitl16-pretrain-lvd1689m"
        proc, model = AutoImageProcessor.from_pretrained(name), AutoModel.from_pretrained(name).eval()
        for i, p in enumerate(todo):
            im = Image.open(p).convert("RGBA")
            bg = Image.new("RGBA", im.size, (0, 0, 0, 255)); bg.alpha_composite(im)
            with torch.no_grad():
                h = model(**proc(images=bg.convert("RGB"), return_tensors="pt")).last_hidden_state[0]
            feats[p.parent.name] = np.concatenate([h[0].numpy(), h[5:].mean(0).numpy()])  # CLS, patches (4 registers)
            if i % 20 == 19:
                np.savez(cache, f=np.array(feats, dtype=object)); print(f"  DINOv3 {i + 1}/{len(todo)}", flush=True)
        np.savez(cache, f=np.array(feats, dtype=object))
    return feats


def colour_stats(path):
    """Mean, std and 10/50/90th percentiles (linear) of the object pixels of a conditioning render, per channel."""
    from PIL import Image
    a = np.asarray(Image.open(path).convert("RGBA"), dtype=np.float32) / 255
    px = a[a[..., 3] > 0.5][:, :3] ** 2.2
    return np.concatenate([px.mean(0), px.std(0), np.percentile(px, [10, 50, 90], axis=0).ravel()])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--prior", required=True, help="predictions to scale (<input>/textured.glb)")
    ap.add_argument("--cond", required=True, help="run dir holding <input>/cond.png (the baked conditioning renders)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--features", default="colour", choices=("colour", "dino", "all", "none"),
                    help="colour: colour statistics of the render + the prediction's mean; dino: DINOv3 tokens; "
                         "all: both; none: one constant factor per channel (the mean over the training objects)")
    args = ap.parse_args()

    from unbake.calibrate import channel_means
    from unbake.evaluation.metrics import material_maps
    from unbake.gltf_io import Glb
    from unbake.uv_bake import to_gltf_images

    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.parent.name for p in Path(args.prior).glob("*/textured.glb"))
    conds = [Path(args.cond) / n / "cond.png" for n in names]
    dino = dino_features(conds, str(out / "dino.npz")) if args.features in ("dino", "all") else {}
    mcache = out / "means.json"
    means = json.loads(mcache.read_text()) if mcache.exists() else {}
    for n in names:
        if n not in means:
            g, p = channel_means(Glb(str(Path(args.data) / n.split("__")[0] / "pbr.glb")),
                                 Glb(str(Path(args.prior) / n / "textured.glb")))
            means[n] = {"gt": g.tolist(), "pred": p.tolist()}
    mcache.write_text(json.dumps(means))

    pred_mean = np.log(np.clip([means[n]["pred"] for n in names], 1e-4, None))
    parts = {"colour": [np.array([colour_stats(c) for c in conds]), pred_mean], "none": [np.zeros((len(names), 1))]}
    parts["dino"] = [np.array([dino[n] for n in names])] if dino else []
    parts["all"] = parts["dino"] + parts["colour"]
    X = np.concatenate(parts[args.features], 1)
    Y = np.log(np.clip([means[n]["gt"] for n in names], 1e-4, None)) - pred_mean   # log scale factor per channel
    obj = np.array([n.split("__")[0] for n in names])
    def fit_predict(tr, te, alpha):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = (X[tr] - mu) / sd
        ym = Y[tr].mean(0)
        W = np.linalg.solve(A.T @ A + alpha * len(A) * np.eye(A.shape[1]), A.T @ (Y[tr] - ym))
        return ((X[te] - mu) / sd) @ W + ym

    # nested leave one object out: the ridge strength is chosen on the training objects only (inner LOO)
    alphas = (0.1, 1, 10, 100, 1000)
    Yhat, chosen = np.zeros_like(Y), {}
    for o in np.unique(obj):
        tr, te = obj != o, obj == o
        inner = []
        for a in alphas:
            e = 0.0
            for o2 in np.unique(obj[tr]):
                tr2, te2 = tr & (obj != o2), obj == o2
                e += np.abs(Y[te2] - fit_predict(tr2, te2, a)).sum()
            inner.append(e)
        chosen[o] = alphas[int(np.argmin(inner))]
        Yhat[te] = fit_predict(tr, te, chosen[o])
    err = lambda y: float(np.abs(y).mean())
    print(f"|log scale error| per channel: none {err(Y):.3f}, mean-only (LOO) {err(Y - np.array([Y[obj != o].mean(0) for o in obj])):.3f}, "
          f"learned {err(Y - Yhat):.3f}")

    for n, yh in zip(names, Yhat):
        if (out / n / "meta.json").exists():
            continue
        scale = np.exp(yh)
        glb = Glb(str(Path(args.prior) / n / "textured.glb"))
        for material in sorted({p.material for p in glb.world_primitives() if p.material is not None}):
            img = glb.material_base_color_image(material)
            size = glb.image(img).size if img is not None else (1024, 1024)
            maps = material_maps(glb, material, size)
            maps["base_color"] = np.clip(maps["base_color"] * scale, 0, 1)
            glb.set_pbr_textures(material, *to_gltf_images(maps))
        (out / n).mkdir(exist_ok=True)
        glb.save(str(out / n / "textured.glb"))
        (out / n / "meta.json").write_text(json.dumps({"method": "learned_brightness", "prior": str(Path(args.prior) / n),
                                                       "scale": scale.tolist(), "features": args.features,
                                                       "alpha": chosen[n.split("__")[0]]}, indent=2))
    print("chosen ridge strengths:", sorted(set(chosen.values())))
    print(f"wrote {len(names)} predictions to {out}")


if __name__ == "__main__":
    main()
