"""Material Anything baseline on assets with baked lighting.

Runs Material Anything (https://github.com/3DTopia/MaterialAnything) in its mode for meshes
that already have a texture: the baked asset is written as mesh.obj + texture_kd.png, MA
renders it from 36 views, estimates albedo / roughness / metallic per view with its
material estimator (lighting-aware, with a confidence mask), back-projects them into the
mesh's UV layout and refines them in UV space. MA keeps the input UVs, so the result maps
are already in the original layout. They are written in the prediction layout of
unbake/predictions.py, so evaluate_uv.py / evaluate_relit.py work unchanged.

    python scripts/baselines/material_anything.py --out output/predictions/material_anything \
        --ma-dir path/to/MaterialAnything --ma-python path/to/ma_env/bin/python

Settings follow MA's bash/test.sh (36 views, UV refinement, --device 2080 i.e. 1024^2 UV
maps), plus --skip_controlnet / --no_update (see MA_ARGS; --skip_controlnet comes from
patches/material_anything_skip_controlnet.patch, apply it in the MA repo with git apply; it
also removes a crash on an undefined project_mask_image). Several texture atlases are packed side by side into one texture for
MA (like its own --use_multiple_objects) and split again afterwards.

Runs under the trellis2 env; MA itself runs in its own env (--ma-python: diffusers 0.28,
pytorch3d, kaolin) as a subprocess.
"""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

os.environ.setdefault("ATTN_BACKEND", "xformers")

import numpy as np
from PIL import Image

from unbake.baselines.common import export_textured_glb, pbr_material, to_u8, uv_coverage
from unbake.views import load_parts

MA_ARGS = ["--add_view_to_prompt", "--ddim_steps", "50", "--new_strength", "1", "--update_strength", "0.5",
           "--view_threshold", "0.1", "--blend", "0", "--dist", "1.2", "--num_viewpoints", "36",
           "--viewpoint_mode", "predefined", "--use_principle", "--update_steps", "0",
           "--update_mode", "heuristic", "--post_process", "--device", "2080",
           "--use_objaverse",  # glTF is Y up, which is what MA's Objaverse mode assumes
           # Textured input: MA estimates materials from renders of texture_kd.png. The
           # ControlNet repaint only produces images that are discarded (skip it), and the
           # "update" step would repaint regions from the text prompt (disable it).
           "--skip_controlnet", "--no_update"]


def write_ma_input(parts, atlases, in_dir, size):
    """mesh.obj (original coordinates, per-corner UVs packed per atlas) + texture_kd.png."""
    k_atlas = len(atlases)
    tex = np.zeros((size, size * k_atlas, 3), np.uint8)
    lines, vts, n_v = ["mtllib mesh.mtl", "usemtl material_0"], [], 0
    faces_out = []
    for a, idx in enumerate(atlases.values()):
        img = Image.fromarray(to_u8(parts[idx[0]]["texture"])).resize((size, size), Image.BILINEAR)
        tex[:, a * size:(a + 1) * size] = np.asarray(img)
        for k in idx:
            p = parts[k]
            v, f, uv = np.asarray(p["mesh"].vertices), np.asarray(p["mesh"].faces), p["uv"]
            lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
            uv_tri = uv[f]  # [F, 3, 2], shift every triangle into the [0, 1] tile, then pack
            uv_tri = uv_tri - np.floor(uv_tri.mean(1, keepdims=True))
            uv_tri[..., 0] = (uv_tri[..., 0] + a) / k_atlas
            base_vt = len(vts)
            vts.extend(uv_tri.reshape(-1, 2))
            for j, tri in enumerate(f):
                c = base_vt + 3 * j
                faces_out.append(f"f {tri[0] + 1 + n_v}/{c + 1} {tri[1] + 1 + n_v}/{c + 2} {tri[2] + 1 + n_v}/{c + 3}")
            n_v += len(v)
    lines += [f"vt {u:.6f} {w:.6f}" for u, w in vts] + faces_out
    (in_dir / "mesh.obj").write_text("\n".join(lines) + "\n")
    (in_dir / "mesh.mtl").write_text("newmtl material_0\nKd 1 1 1\nmap_Kd texture_kd.png\n")
    Image.fromarray(tex).save(in_dir / "texture_kd.png")


def run_asset(path, out_dir, args):
    t0 = time.time()
    parts = load_parts(path)
    atlases = {}
    for k, p in enumerate(parts):
        atlases.setdefault(p["tex_key"], []).append(k)
    work = Path(args.work_dir) / out_dir.name
    shutil.rmtree(work, ignore_errors=True)
    in_dir, ma_out = work / "input", work / "output"
    in_dir.mkdir(parents=True)
    write_ma_input(parts, atlases, in_dir, args.texture_size)

    base = path.stem[:-len("_baked")] if path.stem.endswith("_baked") else path.stem
    prompt = args.prompt.format(name=base.replace("_", " "))
    cmd = [args.ma_python, "scripts/generate_texture_pbr_3d.py",
           "--image2materials_model", "./pretrained_models/material_estimator",
           "--uvrefine_model", "./pretrained_models/material_refiner",
           "--input_dir", str(in_dir), "--output_dir", str(ma_out),
           "--obj_name", "mesh", "--obj_file", "mesh.obj", "--prompt", prompt,
           "--seed", str(args.seed), *MA_ARGS]
    with open(out_dir / "ma_log.txt", "w") as log:
        ret = subprocess.run(cmd, cwd=args.ma_dir, stdout=log, stderr=subprocess.STDOUT,
                             env={**os.environ, "PYTHONPATH": args.ma_dir})
    if ret.returncode != 0:
        raise RuntimeError(f"Material Anything failed (exit {ret.returncode}), see {out_dir / 'ma_log.txt'}")
    t_ma = time.time() - t0

    mat_dir = next(ma_out.rglob("final_albedo_after.png")).parent
    maps = {n: np.asarray(Image.open(mat_dir / f"final_{n}_after.png").convert("RGB" if n == "albedo" else "L"))
            for n in ["albedo", "roughness", "metallic"]}
    shutil.copy(in_dir / "texture_kd.png", out_dir / "ma_input_texture.png")

    k_atlas, materials, atlas_meta = len(atlases), {}, []
    for a, (key, idx) in enumerate(atlases.items()):
        h, w = parts[idx[0]]["texture"].shape[:2]
        if h * w <= 1:
            h = w = args.texture_size
        crop = lambda m: m[:, m.shape[1] * a // k_atlas:m.shape[1] * (a + 1) // k_atlas]
        res = lambda m: np.asarray(Image.fromarray(crop(m)).resize((w, h), Image.BILINEAR))
        bc, rough, metal = res(maps["albedo"]), res(maps["roughness"]), res(maps["metallic"])
        mask = np.zeros((h, w), bool)
        for k in idx:
            mask |= uv_coverage(parts[k]["uv"], np.asarray(parts[k]["mesh"].faces), h, w)
        Image.fromarray(bc).save(out_dir / f"tex{a}_basecolor.png")
        Image.fromarray(rough).save(out_dir / f"tex{a}_roughness.png")
        Image.fromarray(metal).save(out_dir / f"tex{a}_metallic.png")
        Image.fromarray(to_u8(mask.astype(np.float32))).save(out_dir / f"tex{a}_mask.png")
        materials[key] = pbr_material(bc, rough, metal, mask)
        atlas_meta.append({"index": a, "size": [h, w], "parts": [parts[k]["name"] for k in idx],
                           "coverage": round(float(mask.mean()), 4)})
    export_textured_glb(parts, lambda p: materials[p["tex_key"]], out_dir / "textured.glb")
    if not args.keep_work:
        shutil.rmtree(work, ignore_errors=True)

    meta = {"input": str(path), "method": "material_anything", "parts": [p["name"] for p in parts],
            "atlases": atlas_meta, "prompt": prompt, "seed": args.seed, "ma_args": MA_ARGS,
            "texture_size": args.texture_size, "time_s": {"material_anything": round(t_ma, 1)},
            "total_s": round(time.time() - t0, 1)}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta
