"""Blend two predictions' base colors per texel (both in the input's UV layout): w * A + (1 - w) * B, in linear
color; roughness / metallic from A.

    python blend.py --a <ours> --b <supermat> --w 0.5 --output <out>
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unbake.evaluation.metrics import match_materials, material_maps
from unbake.gltf_io import Glb
from unbake.uv_bake import to_gltf_images

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--w", type=float, default=0.5); ap.add_argument("--output", required=True)
args = ap.parse_args()
lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
srgb = lambda c: np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
for n in sorted(p.parent.name for p in Path(args.a).glob("*/textured.glb")):
    out = Path(args.output) / n
    if (out / "meta.json").exists() or not (Path(args.b) / n / "textured.glb").exists():
        continue
    ga, gb = Glb(str(Path(args.a) / n / "textured.glb")), Glb(str(Path(args.b) / n / "textured.glb"))
    same = match_materials(ga, gb)  # B may number its materials differently (SuperMat's export can)
    for m in sorted({p.material for p in ga.world_primitives() if p.material is not None}):
        img = ga.material_base_color_image(m)
        size = ga.image(img).size if img is not None else (1024, 1024)
        ma, mb = material_maps(ga, m, size), material_maps(gb, same[m], size)
        ma["base_color"] = np.clip(srgb(args.w * lin(ma["base_color"]) + (1 - args.w) * lin(mb["base_color"])), 0, 1)
        ga.set_pbr_textures(m, *to_gltf_images(ma))
    out.mkdir(parents=True, exist_ok=True)
    ga.save(str(out / "textured.glb"))
    mp = Path(args.a) / n / "meta.json"; meta = json.load(open(mp)) if mp.exists() else {}
    meta.update({"method": "blend", "a": args.a, "b": args.b, "w": args.w})
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
print("done")
