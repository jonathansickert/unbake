"""
UnBake on one asset: PBR materials (base color, roughness, metallic) for a mesh whose texture has baked-in lighting.

    python main.py --input examples/cauldron_baked.glb --output output/cauldron --sm-dir ../SuperMat --ckpt-dir /tmp/supermat

Writes <output>/textured.glb with the input's geometry and UV layout, and the intermediate steps in <output>/steps/
(see unbake.run).
"""
import argparse

import unbake

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", required=True, help="GLB with the lighting baked into its base color texture")
    ap.add_argument("--output", required=True, help="output folder")
    ap.add_argument("--sm-dir", required=True, help="clone of https://github.com/hyj542682306/SuperMat")
    ap.add_argument("--ckpt-dir", required=True, help="SuperMat checkpoints (oyiya/SuperMat on Hugging Face)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2], help="TRELLIS.2 samples to average")
    args = ap.parse_args()
    print("->", unbake.run(args.input, args.output, args.sm_dir, args.ckpt_dir, args.seeds))
