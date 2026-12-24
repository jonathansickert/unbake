"""
The baselines on every baked asset of a dataset (or on one .glb), in the prediction layout of unbake/predictions.py.
The unguided TRELLIS.2 baseline is `scripts/pipeline.py sample --no-guide`.

    python scripts/baselines.py supermat --input data/objaverse --out output/predictions/supermat \
        --sm-dir path/to/SuperMat --ckpt-dir path/to/SuperMat/checkpoints
    python scripts/baselines.py material-anything --input data/objaverse --out output/predictions/material_anything \
        --ma-dir path/to/MaterialAnything --ma-python path/to/ma-env/bin/python
"""
import argparse
import os
import sys
import traceback
from pathlib import Path

from unbake import DATA, PREDICTIONS, material_anything_baseline, supermat_baseline


def pending(args):
    """(name, input .glb, output folder) of every asset not done yet; output folders are created."""
    inp = Path(args.input).resolve()
    assets = [inp] if inp.is_file() else sorted(inp.glob(args.pattern))
    if not assets:
        sys.exit(f"no assets found in {inp} with pattern {args.pattern}")
    todo = []
    for path in assets:
        name = path.stem if inp.is_file() else str(path.relative_to(inp).with_suffix("")).replace(os.sep, "__")
        out_dir = Path(args.out).resolve() / name
        if (out_dir / "meta.json").exists() and not args.overwrite:
            print(f"skip {name} (done)")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "error.txt").unlink(missing_ok=True)
        todo.append((name, path, out_dir))
    return todo


def supermat(args):
    supermat_baseline(pending(args), args)


def material_anything(args):
    todo = pending(args)
    for i, (name, path, out_dir) in enumerate(todo):
        try:
            meta = material_anything_baseline(path, out_dir, args)
            print(f"[{i + 1}/{len(todo)}] {name}: {meta['total_s']} s", flush=True)
        except Exception as e:
            print(f"[{i + 1}/{len(todo)}] FAILED {name}: {type(e).__name__}: {e}", flush=True)
            (out_dir / "error.txt").write_text(traceback.format_exc())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="baseline", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--input", default=DATA, help="an asset file, or a directory searched with --pattern")
    common.add_argument("--pattern", default="*/*_rot*.glb")
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--texture-size", type=int, default=1024)
    common.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("supermat", parents=[common], help="SuperMat: 6 views, back-projection, UV refinement")
    p.add_argument("--out", default=f"{PREDICTIONS}/supermat")
    p.add_argument("--sm-dir", required=True, help="clone of https://github.com/hyj542682306/SuperMat")
    p.add_argument("--ckpt-dir", required=True, help="SuperMat checkpoints (oyiya/SuperMat on Hugging Face)")
    p.add_argument("--base-model", default="sd2-community/stable-diffusion-2-1")
    p.add_argument("--render-size", type=int, default=1024)
    p.add_argument("--depth-tol", type=float, default=0.01, help="visibility test tolerance (object size 0.9)")
    p.add_argument("--no-refine", action="store_true", help="skip SuperMat's UV refinement")
    p.set_defaults(run=supermat)

    p = sub.add_parser("material-anything", parents=[common], help="Material Anything, mode for textured meshes")
    p.add_argument("--out", default=f"{PREDICTIONS}/material_anything")
    p.add_argument("--ma-dir", required=True, help="clone of https://github.com/3DTopia/MaterialAnything, patched")
    p.add_argument("--ma-python", required=True, help="python of the Material Anything environment")
    p.add_argument("--work-dir", default="/tmp/material_anything_work", help="MA's intermediate renders (large)")
    p.add_argument("--prompt", default="an object", help="text prompt for MA ({name} = input file name; the dataset's "
                                                         "names are lighting names, so neutral by default)")
    p.add_argument("--keep-work", action="store_true")
    p.set_defaults(run=material_anything)

    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
