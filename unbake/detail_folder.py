"""Jonathan's detail recovery (unbake.detail, high-pass) on every prediction of a folder. Run from the repo root."""
import json, os, sys
sys.path.insert(0, os.getcwd())
from pathlib import Path
from unbake.detail import recover, write
from unbake.gltf_io import Glb
src, dst, sigma = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
for meta_path in sorted(src.glob("*/meta.json")):
    out = dst / meta_path.parent.name
    if (out / "meta.json").exists():
        continue
    meta = json.loads(meta_path.read_text())
    os.makedirs(out, exist_ok=True)
    write(str(meta_path.parent / "textured.glb"), recover(Glb(meta["input"]), Glb(str(meta_path.parent / "textured.glb")),
                                                          "highpass", sigma, 2.0), str(out / "textured.glb"))
    (out / "meta.json").write_text(json.dumps({"input": meta["input"], "method": "detail", "sigma": sigma,
                                               "prior": str(meta_path.parent)}, indent=2))
print(f"detail -> {dst}")
