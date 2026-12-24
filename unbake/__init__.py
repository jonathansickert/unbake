"""
UnBake: PBR materials (base color, roughness, metallic) for meshes with baked-in lighting.

    import unbake
    unbake.run("asset_baked.glb", "output/asset", sm_dir="../SuperMat", ckpt_dir="/tmp/supermat")

The steps are importable on their own (from unbake import ensemble, delight_prediction, blend, ...); see
unbake/pipeline/. Names are loaded on first use, so `import unbake` does not import TRELLIS.2.
"""
import importlib
import os

# before TRELLIS.2 is imported anywhere: weights in /tmp by default, xformers attention, less fragmentation
os.environ.setdefault("HF_HOME", "/tmp/hf_cache/")
os.environ["ATTN_BACKEND"] = "xformers"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

_EXPORTS = {
    # the whole pipeline on one asset
    "run": "unbake.pipeline.run",
    # pipeline steps
    "load_pipeline": "unbake.pipeline.sampling", "conditioning": "unbake.pipeline.sampling",
    "shape_latent": "unbake.pipeline.sampling", "guided_sample": "unbake.pipeline.sampling",
    "write_prediction": "unbake.pipeline.sampling",
    "Rebake": "unbake.pipeline.rebake", "voxel_observations": "unbake.pipeline.rebake",
    "ensemble": "unbake.pipeline.ensemble",
    "delight": "unbake.pipeline.delight", "delight_prediction": "unbake.pipeline.delight",
    "load_supermat_sv": "unbake.pipeline.supermat_views", "supermat_sv_views": "unbake.pipeline.supermat_views",
    "fused_maps": "unbake.pipeline.roughness_metallic",
    "blend": "unbake.pipeline.blend",
    # data and assets
    "Glb": "unbake.gltf", "UnbakeDataset": "unbake.dataset", "TrellisFrame": "unbake.uv",
    "material_maps": "unbake.materials", "match_materials": "unbake.materials",
    "input_name": "unbake.predictions", "is_done": "unbake.predictions", "save_prediction": "unbake.predictions",
    "shared_inputs": "unbake.predictions", "PREDICTION_FILE": "unbake.predictions", "METHOD_NAMES": "unbake.predictions",
    "INPUT_AS_ALBEDO": "unbake.predictions", "INPUT_AS_ALBEDO_CONSTANTS": "unbake.predictions",
    # rendering (TRELLIS.2 PBR renderer, held-out cameras and env maps of the evaluation)
    **{n: "unbake.render" for n in ("render_mesh", "render_relit", "render_unlit", "render_materials", "load_envmap",
                                     "held_out_camera", "held_out_cameras", "EVAL_ENV_MAPS", "ENV_MAP_MEAN_LUMINANCE",
                                     "NUM_VIEWS", "RESOLUTION")},
    "COND_YAW_DEG": "unbake.render", "COND_PITCH_DEG": "unbake.render",
    # settings of the method
    "GUIDE_T": "unbake.pipeline.sampling", "ITERS": "unbake.pipeline.sampling", "LR": "unbake.pipeline.sampling",
    "SUPERSAMPLE": "unbake.pipeline.rebake", "VIS_DIRS": "unbake.pipeline.rebake",
    # evaluation
    "uv_metrics": "unbake.evaluation.metrics", "RenderMetrics": "unbake.evaluation.metrics", "CHANNELS": "unbake.evaluation.metrics",
    "add_eval_args": "unbake.evaluation.summary", "evaluation_inputs": "unbake.evaluation.summary",
    "report_all": "unbake.evaluation.summary", "summaries": "unbake.evaluation.summary",
    "scale_invariant": "unbake.evaluation.diagnostics", "per_object": "unbake.evaluation.diagnostics",
    "paired": "unbake.evaluation.diagnostics",
    # paths and UV helpers
    "DATA": "unbake.paths", "OUTPUT": "unbake.paths", "PREDICTIONS": "unbake.predictions",
    "texture_size": "unbake.materials", "uv_surface_weights": "unbake.uv",
}
# exported under another name than in their module
_RENAMED = {
    "write_roughness_metallic": ("unbake.pipeline.roughness_metallic", "write"),
    "supermat_baseline": ("unbake.baselines.supermat", "predict"),
    "supermat_options": ("unbake.baselines.supermat", "options"),
    "material_anything_baseline": ("unbake.baselines.material_anything", "run_asset"),
}
__all__ = sorted([*_EXPORTS, *_RENAMED])


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(_EXPORTS[name]), name)
    if name in _RENAMED:
        module, attr = _RENAMED[name]
        return getattr(importlib.import_module(module), attr)
    raise AttributeError(f"module 'unbake' has no attribute {name!r}")


def __dir__():
    return __all__
