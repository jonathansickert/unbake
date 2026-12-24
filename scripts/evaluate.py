"""
Evaluation of every method in a prediction folder (one subfolder per method; the input-as-albedo baseline is always
included) against the dataset's ground truth. Missing predictions are skipped and reported.

    python scripts/evaluate.py uv    --data $D --predictions $P --output $E    # -> metrics_uv.json
    python scripts/evaluate.py relit --data $D --predictions $P --output $E --no-renders   # -> metrics_relit.json
    python scripts/evaluate.py diagnostics --data $D --predictions $P --output $E \
        --uv $E/metrics_uv.json --relit $E/metrics_relit.json --reference unbake   # -> diagnostics.json

  uv           surface-area-weighted MAE / PSNR of base color, roughness and metallic in the ground truth's UV layout
  relit        prediction and ground truth rendered from 8 held-out views under the env maps in env_maps/eval/ (none
               of them used to create the dataset): LPIPS on the full frame, PSNR / SSIM / MAE on object pixels.
               Writes items/<item>/comparison.png and, without --no-renders, every render in renders/
  diagnostics  scale-invariant base color MAE, and per-object differences of every method to --reference with
               bootstrap intervals and Wilcoxon p-values
"""
import argparse
import json
import os
import re
import time

import numpy as np

from unbake import Glb, add_eval_args, evaluation_inputs, report_all


def write_json(args, name, obj):
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, name), "w") as f:
        json.dump(obj, f, indent=2)
    print(f"\nSaved {args.output}/{name}")


def uv(args):
    from unbake import uv_metrics
    from unbake import INPUT_AS_ALBEDO_CONSTANTS
    dataset, items, methods = evaluation_inputs(args)
    print(f"{len(items)} items, methods: {', '.join(methods)}")
    records, missing = [], {name: [] for name in methods}
    start = time.time()
    for n, index in enumerate(items):
        item = dataset[index]
        gt = item.ground_truth()
        print(f"[{n + 1}/{len(items)}] {item.id[:12]}  ({len(item.lightings)} lighting conditions, {time.time() - start:.0f}s elapsed)")
        for lighting in item.lightings:
            for name, locate in methods.items():
                path, constants = locate(item, lighting)
                if not os.path.isfile(path):
                    missing[name].append(path)
                    continue
                records.append({"item": item.id, "lighting": lighting.name, "method": name, "path": path,
                                "uv": uv_metrics(gt, Glb(path), constants)})
    summary, summary_common = report_all(records, list(methods), missing)
    write_json(args, "metrics_uv.json", {
        "data": args.data, "items": [dataset.ids[i] for i in items], "methods": list(methods),
        "input_as_albedo_constants": INPUT_AS_ALBEDO_CONSTANTS, "summary": summary, "summary_common_pairs": summary_common,
        "missing_predictions": {n: len(p) for n, p in missing.items()}, "records": records})


def relit(args):
    import torch
    from PIL import Image
    from unbake import RenderMetrics, TrellisFrame
    from unbake import (ENV_MAP_MEAN_LUMINANCE, EVAL_ENV_MAPS, NUM_VIEWS, RESOLUTION, held_out_cameras, load_envmap,
                        render_mesh, render_relit)

    dataset, items, methods = evaluation_inputs(args)
    envs = {os.path.basename(p)[:-4]: load_envmap(p, ENV_MAP_MEAN_LUMINANCE) for p in EVAL_ENV_MAPS}
    assert envs, "no eval env maps found in env_maps/eval/"
    cameras = held_out_cameras(NUM_VIEWS)
    render_metrics = RenderMetrics()
    print(f"{len(items)} items, methods: {', '.join(methods)}")
    print(f"Relighting: {NUM_VIEWS} held-out views under {len(envs)} eval env maps: {', '.join(envs)}")
    slug = lambda name: re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    u8 = lambda t: (t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    thumb = lambda t: np.asarray(Image.fromarray((t.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).resize((256, 256)))

    def save_comparison(item, lighting, renders):
        """One block per env map; rows = ground truth, then each method; first 4 views."""
        rows = [np.concatenate([thumb(r[env][v]) for v in range(min(4, NUM_VIEWS))], 1) for env in envs for r in renders.values()]
        out = os.path.join(args.output, "items", item.id)
        os.makedirs(out, exist_ok=True)
        Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(out, "comparison.png"))
        with open(os.path.join(out, "comparison.txt"), "w") as f:
            f.write(f"lighting of the input: {lighting.name}\nrows per env map ({', '.join(envs)}): {', '.join(renders)}\n")

    def save_renders(renders, path):
        """Full-resolution grid: rows = env maps, columns = views."""
        if args.no_renders:
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.fromarray(np.concatenate([np.concatenate([u8(renders[env][v]) for v in range(NUM_VIEWS)], 1) for env in envs], 0)).save(path)

    records, missing = [], {name: [] for name in methods}
    start = time.time()
    for n, index in enumerate(items):
        item = dataset[index]
        gt = item.ground_truth()
        frame = TrellisFrame.of(gt)  # same placement for all
        gt_renders, masks = render_relit(render_mesh(gt, frame), envs, cameras, RESOLUTION)
        render_dir = os.path.join(args.output, "renders", item.id)
        save_renders(gt_renders, os.path.join(render_dir, "ground_truth.png"))
        print(f"[{n + 1}/{len(items)}] {item.id[:12]}  ({len(item.lightings)} lighting conditions, {time.time() - start:.0f}s elapsed)")
        for li, lighting in enumerate(item.lightings):
            comparison = {"ground truth": gt_renders}
            for name, locate in methods.items():
                path, constants = locate(item, lighting)
                if not os.path.isfile(path):
                    missing[name].append(path)
                    continue
                renders, _ = render_relit(render_mesh(Glb(path), frame, constants), envs, cameras, RESOLUTION)
                records.append({"item": item.id, "lighting": lighting.name, "method": name, "path": path,
                                "relit": {env: render_metrics(renders[env], gt_renders[env], masks) for env in envs}})
                save_renders(renders, os.path.join(render_dir, slug(name), f"{lighting.name}.png"))
                if li == 0:
                    comparison[name] = renders
                del renders
            if li == 0:
                save_comparison(item, lighting, comparison)
        del gt_renders, masks
        torch.cuda.empty_cache()

    summary, summary_common = report_all(records, list(methods), missing, num_envs=len(envs), num_views=NUM_VIEWS)
    write_json(args, "metrics_relit.json", {
        "data": args.data, "items": [dataset.ids[i] for i in items], "methods": list(methods),
        "env_maps": EVAL_ENV_MAPS, "env_map_mean_luminance": ENV_MAP_MEAN_LUMINANCE, "num_views": NUM_VIEWS,
        "resolution": RESOLUTION, "summary": summary, "summary_common_pairs": summary_common,
        "missing_predictions": {n: len(p) for n, p in missing.items()}, "records": records})
    if not args.no_renders:
        with open(os.path.join(args.output, "renders", "README.txt"), "w") as f:
            f.write(f"Rows = env maps ({', '.join(envs)}), columns = {NUM_VIEWS} held-out views at {RESOLUTION}px.\n")


def diagnostics(args):
    from unbake import paired, per_object, scale_invariant
    out_path = os.path.join(args.output, "diagnostics.json")
    si = json.load(open(out_path)).get("scale_invariant", {}) if os.path.isfile(out_path) else {}
    dataset, items, methods = evaluation_inputs(args)
    for index in items:
        item = dataset[index]
        gt = None
        for lighting in item.lightings:
            for name, locate in methods.items():
                path, constants = locate(item, lighting)
                k = f"{name}|{item.id}|{lighting.name}"
                if k in si or not os.path.isfile(path):
                    continue
                gt = gt or item.ground_truth()
                si[k] = scale_invariant(gt, Glb(path), constants)
        print(f"{item.id[:12]} done", flush=True)

    rows = [{"method": k.split("|")[0], "item": k.split("|")[1], **v} for k, v in si.items()]
    names = [n for n in methods if any(r["method"] == n for r in rows)]
    print("\nBase color, mean over inputs: MAE, scale-invariant MAE (one scale / per channel), brightness log ratio")
    print(f"{'method':<34}{'MAE':>8}{'si1':>8}{'si3':>8}{'log b':>8}")
    for n in names:
        rr = [r for r in rows if r["method"] == n]
        print(f"{n:<34}" + "".join(f"{np.mean([r[c] for r in rr]):8.4f}" for c in ("MAE", "si1_MAE", "si3_MAE", "log_brightness_ratio")))
    for n in names:  # does the prediction get the brightness of dark / bright objects wrong?
        rr = [r for r in rows if r["method"] == n]
        slope = np.polyfit(np.log([r["gt_brightness"] for r in rr]), [r["log_brightness_ratio"] for r in rr], 1)[0]
        print(f"  {n}: slope of log(pred/gt brightness) over log(gt brightness): {slope:+.2f}")

    stats = {}
    metrics = {f"uv {c}": (json.load(open(args.uv))["records"], lambda r, c=c: r["uv"][c]["MAE"], True)
               for c in ("base_color", "roughness", "metallic")}
    metrics["uv base_color si3"] = (rows, lambda r: r["si3_MAE"], True)
    if args.relit:
        relit_records = json.load(open(args.relit))["records"]
        for k, lower in (("LPIPS", True), ("PSNR", False), ("SSIM", False)):
            metrics[f"relit {k}"] = (relit_records, lambda r, k=k: float(np.mean([e[k] for e in r["relit"].values()])), lower)
    print(f"\nPer object (n = objects), difference to {args.reference}: mean [95% bootstrap CI], Wilcoxon p, objects better")
    for label, (recs, key, lower) in metrics.items():
        po = per_object(recs, key)
        if args.reference not in po:
            continue
        print(f"\n{label}")
        for n in names:
            if n == args.reference or n not in po:
                continue
            s = paired(po, n, args.reference, lower)
            stats.setdefault(label, {})[n] = s
            print(f"  {n:<32}{s['diff']:+9.4f} [{s['ci'][0]:+.4f}, {s['ci'][1]:+.4f}]  p={s['p']:.3f}  {s['wins']}/{s['n']}")
    os.makedirs(args.output, exist_ok=True)
    json.dump({"reference": args.reference, "scale_invariant": si, "paired": stats}, open(out_path, "w"), indent=1)
    print(f"\nSaved {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="evaluation", required=True)
    p = sub.add_parser("uv", help="material accuracy in UV space")
    add_eval_args(p)
    p.set_defaults(run=uv)
    p = sub.add_parser("relit", help="relighting under held-out env maps")
    add_eval_args(p)
    p.add_argument("--no-renders", action="store_true", help="don't save the full-resolution relit renders")
    p.set_defaults(run=relit)
    p = sub.add_parser("diagnostics", help="scale-invariant MAE, per-object paired tests")
    add_eval_args(p)
    p.add_argument("--uv", required=True, help="metrics_uv.json")
    p.add_argument("--relit", default=None, help="metrics_relit.json")
    p.add_argument("--reference", default="unbake")
    p.set_defaults(run=diagnostics)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
