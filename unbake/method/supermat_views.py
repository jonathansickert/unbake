"""
SuperMat single-view roughness / metallic on 16 views of the baked asset, fused onto surface points.

  1. Unlit orthographic renders of the baked texture on N views on a Fibonacci sphere, with depth maps.
  2. SuperMat's single-view network (supermat.pth) predicts roughness and metallic per view, each view independently.
  3. fuse(): every surface point is projected into every view where it is visible (depth test) and faces the
     camera (cos > MIN_COS); the predictions are averaged with weights cos^2. Per channel, the weighted standard
     deviation sigma_k across views gives a confidence w_k = 1 / (1 + (sigma_k / tau_k)^2), tau_k = median of
     sigma_k; points seen in fewer than 2 views get w = 0.

roughness_metallic.py fuses the saved predictions per texel into the UV layout. The renders are only SuperMat's
input and are deleted; the predictions (~1 MB per input) are kept:

    <output>/<item id>__<lighting name>/supermat_sv_pred/<view>/{roughness,metallic}.png
                                       /done

    python -m unbake.method.supermat_views --data data/objaverse --output output/predictions/supermat_sv16 \
        --sm-dir ../SuperMat --ckpt-dir /tmp/supermat
"""
import argparse
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from unbake.baselines.common import to_u8
from unbake.dataset import UnbakeDataset
from unbake.predictions import input_name
from unbake.views import EXTENT, c2w_matrix, fibonacci_views, render_ortho, to_view, view_parts

NUM_VIEWS = 16
SEED = 42
CHANNELS = ("roughness", "metallic")
MIN_COS = 0.1


class _InDir:
    """Temporarily chdir (SuperMat imports its src/ package relative to its repo)."""

    def __init__(self, path):
        self.path = os.path.abspath(path)

    def __enter__(self):
        self.cwd = os.getcwd()
        os.chdir(self.path)

    def __exit__(self, *exc):
        os.chdir(self.cwd)


def load_supermat_sv(sm_dir, ckpt_dir, base_model="sd2-community/stable-diffusion-2-1"):
    """SuperMat single-view pipeline: (inference module, pipeline, repo dir)."""
    import argparse
    import sys
    sm_dir = os.path.abspath(sm_dir)
    sys.path.insert(0, sm_dir)
    with _InDir(sm_dir):
        import inference_supermat as sv
        pipe = sv.build_pipeline(argparse.Namespace(base_model=base_model, device="cuda",
                                                    checkpoint=os.path.join(os.path.abspath(ckpt_dir), "supermat.pth")))
    return sv, pipe, sm_dir


@torch.no_grad()
def supermat_sv_views(input_path, work_dir, supermat, num_views=NUM_VIEWS, render_size=512, seed=SEED):
    """Unlit renders on N Fibonacci views and SuperMat single-view roughness / metallic for each
    (supermat: from load_supermat_sv). Returns views, images, depths, preds {channel: [(H, W, 1)]};
    renders and predictions go to work_dir."""
    sv, pipe, sm_dir = supermat if supermat is not None else (None, None, None)
    work_dir = Path(work_dir).resolve()
    views = fibonacci_views(num_views)
    images, depths = render_ortho(view_parts(input_path), render_size, views)
    case, pred_dir = work_dir / "supermat_sv_views", work_dir / "supermat_sv_pred"
    if supermat is not None:  # None: only read the predictions already in work_dir (nothing is written)
        case.mkdir(parents=True, exist_ok=True)
        for k, im in enumerate(images):
            Image.fromarray(to_u8(im.cpu().numpy()), "RGBA").save(case / f"color_{k:04d}.png")
        with _InDir(sm_dir):
            for k in range(len(views)):
                sv.run_one_image(pipe, case / f"color_{k:04d}.png", pred_dir / f"{k:04d}", 512, seed, False,
                                 torch.device("cuda"))
        shutil.rmtree(case)  # the renders are only SuperMat's input (regenerable); keeps the disk footprint small
    load = lambda n, k: torch.tensor(np.asarray(Image.open(pred_dir / f"{k:04d}" / f"{n}.png").convert("L").resize(
        (render_size, render_size), Image.BILINEAR)), dtype=torch.float32, device="cuda")[..., None] / 255
    preds = {c: [load(c, k) for k in range(len(views))] for c in CHANNELS}
    return views, images, depths, preds


@torch.no_grad()
def fuse(views, depths, preds, pos, nrm, depth_tol=0.01):
    """
    pos, nrm: voxel centers / normals (M, 3) in TRELLIS space. Returns {channel: value (M, C)},
    {channel: weight (M,)}, number of views (M,).
    """
    size = depths[0].shape[0]
    p = pos * EXTENT
    vals = {c: [] for c in CHANNELS}
    wts = []
    for (cam, up), dmap, k in zip(views, depths, range(len(views))):
        x, y, d = to_view(p, c2w_matrix(cam, up))
        to_cam = torch.tensor(cam, dtype=torch.float32, device=p.device)
        cos = (nrm @ (to_cam / to_cam.norm())).clamp(min=0)
        px = ((x / 0.5 + 1) / 2 * size).long().clamp(0, size - 1)
        py = ((1 - (y / 0.5 + 1) / 2) * size).long().clamp(0, size - 1)
        visible = (d <= dmap[py, px] + depth_tol) & (cos > MIN_COS)
        grid = torch.stack([x / 0.5, -(y / 0.5)], -1)[None, None]
        for c in CHANNELS:
            m = preds[c][k]
            vals[c].append(F.grid_sample(m.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False)[0, :, 0].T)
        wts.append(cos ** 2 * visible)
    W = torch.stack(wts)                       # (V, M)
    nviews = (W > 0).sum(0)
    wsum = W.sum(0).clamp(min=1e-8)
    value, weight = {}, {}
    for c in CHANNELS:
        V = torch.stack(vals[c])               # (V, M, C)
        mean = (W[..., None] * V).sum(0) / wsum[:, None]
        sigma = ((W[..., None] * (V - mean) ** 2).sum(0) / wsum[:, None]).sqrt().mean(-1)
        ok = nviews >= 2
        tau = sigma[ok].median().clamp(min=1e-6) if ok.any() else torch.tensor(1.0, device=p.device)
        w = 1 / (1 + (sigma / tau) ** 2)
        value[c], weight[c] = mean, torch.where(ok, w, torch.zeros_like(w))
    return value, weight, nviews


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="dataset root")
    ap.add_argument("--output", required=True)
    ap.add_argument("--sm-dir", required=True, help="clone of https://github.com/hyj542682306/SuperMat")
    ap.add_argument("--ckpt-dir", required=True, help="folder with supermat.pth (oyiya/SuperMat on Hugging Face)")
    args = ap.parse_args()
    model = None  # loaded only if some input still needs it
    for item in UnbakeDataset(args.data):
        for lighting in item.lightings:
            out = Path(args.output) / input_name(item, lighting)
            if (out / "done").exists():
                continue
            model = model or load_supermat_sv(args.sm_dir, args.ckpt_dir)
            supermat_sv_views(lighting.baked_path, out, model)
            (out / "done").write_text("ok\n")
            print(out.name, flush=True)


if __name__ == "__main__":
    main()
