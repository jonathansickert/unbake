"""
Upper bound of any latent-space method: encode the ground-truth PBR materials with the TRELLIS.2 texture encoder,
decode them again and bake into the input's UV layout. Written in the prediction layout (unbake/predictions.py),
so the evaluation applies directly; its error is the best guidance in the texture latent can reach.

    python -m unbake.latent_upper_bound --data data --output output/predictions/latent_upper_bound
"""
import os

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import time

import numpy as np
import torch
import trimesh

import unbake.guided_trellis2 as G  # sets up the attention backend before TRELLIS.2 is imported
import o_voxel
from trellis2 import models
from trellis2.modules.sparse import SparseTensor
from unbake.baselines.common import load_parts, normalization
from unbake.dataset import UnbakeDataset
from unbake.paths import DATA
from unbake.predictions import PREDICTIONS, input_name
from unbake.uv_bake import TrellisFrame

LAYOUT = {"base_color": slice(0, 3), "metallic": slice(3, 4), "roughness": slice(4, 5), "alpha": slice(5, 6)}


@torch.no_grad()
def reconstruct(gt_path, enc, dec, resolution):
    """Ground truth in TRELLIS space -> PBR voxels (TRELLIS.2's voxelizer) -> encode -> decode, values in [0, 1]."""
    parts = load_parts(gt_path)
    center, scale = normalization(np.concatenate([p["mesh"].vertices for p in parts]))
    scene = trimesh.load(gt_path, force="scene", process=False)
    m = np.eye(4)
    m[:3, 3] = -center
    s = np.diag([scale, scale, scale, 1.0])
    r = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])  # (x, y, z) -> (x, -z, y)
    scene.apply_transform(r @ s @ m)
    coords, attr = o_voxel.convert.textured_mesh_to_volumetric_attr(
        scene, grid_size=resolution, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]])
    feats = torch.cat([attr[k] for k in LAYOUT], -1).float() / 255 * 2 - 1
    x = SparseTensor(feats.cuda(), torch.cat([torch.zeros_like(coords[:, :1]), coords], -1).int().cuda())
    z = enc(x)
    return dec(z) * 0.5 + 0.5, int(feats.shape[0]), int(z.coords.shape[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default=DATA, help="dataset root")
    parser.add_argument("--output", default=os.path.join(PREDICTIONS, "latent_upper_bound"))
    parser.add_argument("--resolution", type=int, default=1024)
    args = parser.parse_args()

    from huggingface_hub import snapshot_download
    snap = snapshot_download(G.REPO, allow_patterns=["ckpts/tex_enc_*", "ckpts/tex_dec_*"])
    enc = models.from_pretrained(f"{snap}/ckpts/tex_enc_next_dc_f16c32_fp16").cuda().eval()
    dec = models.from_pretrained(f"{snap}/ckpts/tex_dec_next_dc_f16c32_fp16").cuda().eval()
    dataset = UnbakeDataset(args.data)
    for index in range(len(dataset)):
        item = dataset[index]
        todo = [l for l in item.lightings
                if not os.path.isfile(os.path.join(args.output, input_name(item, l), "meta.json"))]
        if not todo:
            continue
        t0 = time.time()
        rec, n_vox, n_lat = reconstruct(item.ground_truth_path, enc, dec, args.resolution)
        for lighting in todo:
            out_dir = os.path.join(args.output, input_name(item, lighting))
            os.makedirs(out_dir, exist_ok=True)
            frame = TrellisFrame(np.concatenate([p.positions for p in lighting.baked().world_primitives()]))
            G.write_prediction(lighting.baked_path, frame, rec, args.resolution, os.path.join(out_dir, "textured.glb"))
            with open(os.path.join(out_dir, "meta.json"), "w") as f:
                json.dump({"input": lighting.baked_path, "method": "latent_upper_bound", "resolution": args.resolution,
                           "n_pbr_voxels": n_vox, "n_latent": n_lat}, f, indent=2)
        print(f"{item.id[:12]}: {n_vox} PBR voxels -> {n_lat} latents, {len(todo)} inputs, {time.time() - t0:.0f} s",
              flush=True)
        del rec
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
