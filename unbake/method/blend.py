"""
Blend of two predictions' base colors per texel (both in the input's UV layout): w * A + (1 - w) * B in linear
color; roughness / metallic from A. UnBake is the 50/50 blend of the de-lit ensemble with SuperMat's base color.

    python -m unbake.method.blend --a output/predictions/unbake --b output/predictions/supermat --w 0.5 \
        --output output/predictions/average
"""
import argparse
import json
from pathlib import Path

import numpy as np

from unbake.gltf import Glb
from unbake.materials import match_materials, material_maps, texture_size
from unbake.predictions import PREDICTION_FILE
from unbake.uv import to_gltf_images


def to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", required=True, help="prediction folder: base color weight w, roughness / metallic")
    ap.add_argument("--b", required=True, help="prediction folder: base color weight 1 - w")
    ap.add_argument("--w", type=float, default=0.5)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    for n in sorted(p.parent.name for p in Path(args.a).glob(f"*/{PREDICTION_FILE}")):
        out = Path(args.output) / n
        if (out / "meta.json").exists() or not (Path(args.b) / n / PREDICTION_FILE).exists():
            continue
        ga, gb = Glb(str(Path(args.a) / n / PREDICTION_FILE)), Glb(str(Path(args.b) / n / PREDICTION_FILE))
        same = match_materials(ga, gb)  # B may number its materials differently (SuperMat's export can)
        for m in sorted({p.material for p in ga.world_primitives() if p.material is not None}):
            size = texture_size(ga, m)
            ma, mb = material_maps(ga, m, size), material_maps(gb, same[m], size)
            ma["base_color"] = np.clip(to_srgb(args.w * to_linear(ma["base_color"]) + (1 - args.w) * to_linear(mb["base_color"])), 0, 1)
            ga.set_pbr_textures(m, *to_gltf_images(ma))
        out.mkdir(parents=True, exist_ok=True)
        ga.save(str(out / PREDICTION_FILE))
        mp = Path(args.a) / n / "meta.json"
        meta = json.load(open(mp)) if mp.exists() else {}
        meta.update({"method": "blend", "a": args.a, "b": args.b, "w": args.w})
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print("done")


if __name__ == "__main__":
    main()
