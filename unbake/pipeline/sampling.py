"""
TRELLIS.2 material stage with rebake guidance.

At the steps with t <= 0.8 of the rectified-flow sampler, the clean-latent estimate x0 is decoded with the frozen
material decoder, the rebake loss (rebake.py) is evaluated on the decoded base color, and x0 is corrected by a few
gradient steps through the decoder only; sampling then continues from the corrected x0 with the predicted noise.
All networks stay frozen. Without a Rebake object the same loop gives the unguided TRELLIS.2 sample.
"""
import numpy as np
import torch
from xformers.ops.fmha import dispatch as _xformers_dispatch

_xformers_dispatch._set_use_fa3(False)  # the FA3 kernel crashes on Blackwell GPUs

from trellis2 import models
from trellis2.pipelines import Trellis2TexturingPipeline, rembg

import trimesh

from unbake.gltf import Glb
from unbake.materials import texture_size
from unbake.render import render_unlit
from unbake.uv import TrellisFrame, bake_voxels_to_uv, merge, to_gltf_images

REPO = "microsoft/TRELLIS.2-4B"
GUIDE_T = (0.0, 0.8)  # guide the steps with GUIDE_T[0] <= t <= GUIDE_T[1]
ITERS = 3             # gradient steps per guided sampler step
LR = 0.05             # RMS step size in normalized latent units, at the first guided step
LOSS_SCALE = 1e4      # the decoder runs in fp16: small gradients would underflow


def load_pipeline(resolution):
    rembg.BiRefNet = lambda **kwargs: None
    Trellis2TexturingPipeline.model_names_to_load = []
    pipeline = Trellis2TexturingPipeline.from_pretrained(REPO, config_file="texturing_pipeline.json")
    pipeline.low_vram = True
    pipeline.cuda()
    for name in ("shape_slat_encoder", f"tex_slat_flow_model_{resolution}", "tex_slat_decoder"):
        path = pipeline._pretrained_args["models"][name]
        pipeline.models[name] = models.from_pretrained(f"{REPO}/{path}" if path.startswith("ckpts/") else path).eval()
    # The decoder weights keep requires_grad=True: flex_gemm's sparse-conv backward crashes when they don't
    # (it reshapes a None weight gradient). Only d loss / d latent is taken (autograd.grad), so they never change.
    if resolution == 1024:  # backprop through the decoder at 1024^3 does not fit in 24 GB without checkpointing
        for m in pipeline.models["tex_slat_decoder"].modules():
            if hasattr(m, "use_checkpoint"):
                m.use_checkpoint = True
    # texture-stage CFG off, as released
    pipeline.tex_slat_sampler_params.update(guidance_strength=1.0, guidance_interval=[0.6, 0.9], guidance_rescale=0.0)
    return pipeline


@torch.no_grad()
def conditioning(pipeline, glb: Glb, frame: TrellisFrame, resolution: int):
    """The conditioning image (unlit render of the baked texture) and its DINOv3 features on the CPU."""
    image = render_unlit(glb, frame)
    cond = pipeline.get_cond([pipeline.preprocess_image(image)], resolution, include_neg_cond=False)["cond"].cpu()
    return image, cond


@torch.no_grad()
def shape_latent(pipeline, glb: Glb, frame: TrellisFrame, resolution: int):
    """TRELLIS.2 shape latent of the input mesh (the geometry is kept, only the materials are sampled)."""
    positions, _, faces = merge(glb.world_primitives(), frame)
    return pipeline.encode_shape_slat(trimesh.Trimesh(vertices=positions, faces=faces, process=False), resolution)


def guided_sample(pipeline, flow, decoder, cond, shape_slat, rebake, seed, offload_flow=True):
    """TRELLIS.2 texture-latent sampling (as Trellis2TexturingPipeline.sample_tex_slat) with rebake guidance at the
    steps in GUIDE_T; rebake=None gives the unguided sample. Returns the texture latent and the per-iteration stats.

    Each guided step normalizes the gradient to unit RMS and rescales it to RMS lr_t. The step size shrinks with the
    posterior variance of x0 given x_t (Pokle et al. 2024; for x_t = (1 - t) x0 + t eps and unit-variance data
    nu_t^2 = t^2 / (t^2 + (1 - t)^2)), relative to the first guided step: lr_t = LR * nu_t^2 / nu_t0^2.
    offload_flow moves the flow model to the CPU during the corrections (dense meshes at 1024^3 do not fit into
    24 GB otherwise); the result is the same."""
    sampler = pipeline.tex_slat_sampler
    params = dict(pipeline.tex_slat_sampler_params)
    steps, rescale_t = params.pop("steps", 50), params.pop("rescale_t", 1.0)
    s_std = torch.tensor(pipeline.shape_slat_normalization["std"])[None].cuda()
    s_mean = torch.tensor(pipeline.shape_slat_normalization["mean"])[None].cuda()
    t_std = torch.tensor(pipeline.tex_slat_normalization["std"])[None].cuda()
    t_mean = torch.tensor(pipeline.tex_slat_normalization["mean"])[None].cuda()
    shape_n = (shape_slat - s_mean) / s_std
    torch.manual_seed(seed)
    x = shape_n.replace(feats=torch.randn(shape_n.coords.shape[0], flow.in_channels - shape_n.feats.shape[1]).cuda())
    t_seq = np.linspace(1, 0, steps + 1)
    t_seq = (rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)).tolist()
    sig = sampler.sigma_min
    nu2 = lambda t: t * t / (t * t + (1 - t) ** 2)
    rms = lambda x: x.pow(2).mean().sqrt() + 1e-12
    guided = [t for t in t_seq[:-1] if GUIDE_T[0] <= t <= GUIDE_T[1]]
    nu2_first = nu2(guided[0]) if guided else 1.0
    history = []
    for i in range(steps):
        t, t_prev = t_seq[i], t_seq[i + 1]
        with torch.no_grad():
            x0, eps, v = sampler._get_model_prediction(flow, x, t, cond["cond"], neg_cond=cond["neg_cond"],
                                                       concat_cond=shape_n, **params)
        if rebake is None or not (GUIDE_T[0] <= t <= GUIDE_T[1]):
            x = x - (t - t_prev) * v
            continue
        f = x0.feats.detach().clone().requires_grad_(True)
        lr_t = LR * (nu2(t) / nu2_first)
        if offload_flow:  # the flow transformer (~2.6 GB) idles during the decoder backward passes
            flow.cpu()
            torch.cuda.empty_cache()
        for k in range(ITERS):
            with torch.enable_grad():
                pbr = decoder(x0.replace(f) * t_std + t_mean) * 0.5 + 0.5
                loss, stats = rebake(pbr)
                grad = torch.autograd.grad(loss * LOSS_SCALE, f)[0]
            g = grad / rms(grad)
            history.append({"step": i, "t": round(t, 4), "iter": k, **stats})
            f = (f - lr_t * g / rms(g)).detach().requires_grad_(True)
            del pbr, loss, g, grad
        if offload_flow:
            flow.cuda()
        x0 = x0.replace(f.detach())
        x = x0 * (1 - t_prev) + eps * (sig + (1 - sig) * t_prev)  # re-interpolate with the predicted noise
    return x * t_std + t_mean, history


def write_prediction(glb_path, frame, pbr, resolution, out_path):
    """Bake the decoded voxel materials into the input's UV layout and save the input with them."""
    glb = Glb(glb_path)
    prims = glb.world_primitives()
    for material in sorted({p.material for p in prims if p.material is not None}):
        maps = bake_voxels_to_uv([p for p in prims if p.material == material], frame, pbr, resolution,
                                 texture_size(glb, material))
        glb.set_pbr_textures(material, *to_gltf_images(maps))
    glb.save(out_path)
