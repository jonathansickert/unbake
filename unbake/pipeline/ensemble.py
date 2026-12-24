"""
Ensemble of predictions: the per-texel mean of several predictions of the same input (e.g. TRELLIS.2 samples with
different seeds). The error of a single sample is largely variance between samples, so the mean base color of a few
seeds is closer to the ground truth than any single seed.
"""
import numpy as np

from unbake.gltf import Glb
from unbake.materials import material_maps, texture_size
from unbake.predictions import INPUT_AS_ALBEDO_CONSTANTS
from unbake.uv import to_gltf_images


def ensemble(input_path: str, member_paths: list[str], const_rm: bool = False) -> Glb:
    """The baked input with the mean material maps of the members (all in its UV layout). const_rm: roughness 0.5 and
    metallic 0 instead of the mean."""
    preds = [Glb(str(p)) for p in member_paths]
    glb = Glb(input_path)  # write into the baked input, so geometry and UV layout stay the input's
    for material in sorted({p.material for p in glb.world_primitives() if p.material is not None}):
        size = texture_size(glb, material)
        maps = [material_maps(g, material, size) for g in preds]
        mean = {k: np.mean([m[k] for m in maps], 0) for k in ("base_color", "roughness", "metallic")}
        if const_rm:
            for k in ("roughness", "metallic"):
                mean[k] = np.full_like(mean[k], INPUT_AS_ALBEDO_CONSTANTS[k])
        glb.set_pbr_textures(material, *to_gltf_images(mean))
    return glb
