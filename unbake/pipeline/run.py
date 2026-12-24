"""
UnBake on one asset: all steps of the pipeline, from a baked .glb to the PBR .glb (unbake.run).
"""
import gc
from pathlib import Path

import torch

from unbake.baselines.supermat import options as supermat_options, predict as supermat_baseline
from unbake.gltf import Glb
from unbake.pipeline import sampling as S
from unbake.pipeline.blend import blend
from unbake.pipeline.delight import delight_prediction
from unbake.pipeline.ensemble import ensemble
from unbake.pipeline.rebake import Rebake, voxel_observations
from unbake.pipeline.roughness_metallic import fused_maps, write
from unbake.pipeline.supermat_views import load_supermat_sv, supermat_sv_views
from unbake.predictions import PREDICTION_FILE
from unbake.uv import TrellisFrame

RESOLUTION = 1024
SEEDS = (42, 1, 2)


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def run(input_path, output, sm_dir, ckpt_dir, seeds=SEEDS) -> Path:
    """PBR materials for the mesh in input_path (a .glb whose base color texture has baked lighting). Returns
    <output>/textured.glb (the input's geometry and UV layout); the intermediate steps are kept in <output>/steps/.

      1. TRELLIS.2 material samples, guided by the rebake loss, one per seed; their mean
      2. de-lighting: the base color at texture resolution, baked color / fitted shading
      3. roughness / metallic from SuperMat's single-view network on 16 views, fused into the UV layout
      4. base color blended 50/50 (linear color) with the SuperMat baseline's

    sm_dir: clone of https://github.com/hyj542682306/SuperMat; ckpt_dir: its checkpoints (oyiya/SuperMat)."""
    input_path, output = str(input_path), Path(output)
    steps = output / "steps"
    steps.mkdir(parents=True, exist_ok=True)
    glb = Glb(input_path)
    frame = TrellisFrame.of(glb)

    # 1. guided TRELLIS.2 samples and their mean
    pipeline = S.load_pipeline(RESOLUTION)
    image, cond = S.conditioning(pipeline, glb, frame, RESOLUTION)
    image.save(steps / "cond.png")
    pipeline.image_cond_model = None
    _free()
    shape = S.shape_latent(pipeline, glb, frame, RESOLUTION)
    rebake = Rebake(voxel_observations(glb, frame, RESOLUTION), RESOLUTION)
    flow = pipeline.models[f"tex_slat_flow_model_{RESOLUTION}"].cuda()
    decoder = pipeline.models["tex_slat_decoder"].cuda()
    cond = {"cond": cond.cuda(), "neg_cond": torch.zeros_like(cond).cuda()}
    samples = []
    for seed in seeds:
        slat, _ = S.guided_sample(pipeline, flow, decoder, cond, shape, rebake, seed)
        with torch.no_grad():
            pbr = decoder(slat) * 0.5 + 0.5
        samples.append(steps / f"guided_s{seed}.glb")
        S.write_prediction(input_path, frame, pbr, RESOLUTION, str(samples[-1]))
        print(f"sample {len(samples)}/{len(seeds)} (seed {seed}): rebake loss {rebake(pbr)[1]['rebake']:.5f}", flush=True)
        del slat, pbr
        _free()
    del pipeline, flow, decoder, shape, rebake, cond
    _free()
    ensemble(input_path, samples).save(str(steps / "guided_ensemble.glb"))

    # 2. de-lighting
    delit, _ = delight_prediction(input_path, steps / "guided_ensemble.glb")
    delit.save(str(steps / "guided_ensemble_delit.glb"))
    _free()

    # 3. SuperMat single-view roughness / metallic, fused into the UV layout
    model = load_supermat_sv(sm_dir, ckpt_dir)
    supermat_sv_views(input_path, steps / "supermat_views", model)
    del model
    _free()
    maps = fused_maps(Glb(str(steps / "guided_ensemble_delit.glb")), input_path, str(steps / "supermat_views"))
    write(str(steps / "guided_ensemble_delit.glb"), maps, str(steps / "unbake_no_blend.glb"))

    # 4. blend with the SuperMat baseline's base color
    sm_out = steps / "supermat"
    sm_out.mkdir(exist_ok=True)
    supermat_baseline([("supermat", Path(input_path).resolve(), sm_out.resolve())], supermat_options(sm_dir, ckpt_dir))
    out = output / PREDICTION_FILE
    blend(steps / "unbake_no_blend.glb", sm_out / PREDICTION_FILE, 0.5).save(str(out))
    return out
