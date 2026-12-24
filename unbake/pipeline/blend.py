"""
Blend of two predictions' base colors per texel (both in the input's UV layout): w * A + (1 - w) * B in linear
color; roughness / metallic from A. UnBake is the 50/50 blend of the de-lit ensemble with SuperMat's base color.
"""
import numpy as np

from unbake.gltf import Glb
from unbake.materials import match_materials, material_maps, texture_size
from unbake.uv import to_gltf_images


def to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)


def blend(a_path: str, b_path: str, w: float = 0.5) -> Glb:
    """Prediction A with the base color w * A + (1 - w) * B."""
    ga, gb = Glb(str(a_path)), Glb(str(b_path))
    same = match_materials(ga, gb)  # B may number its materials differently (SuperMat's export can)
    for m in sorted({p.material for p in ga.world_primitives() if p.material is not None}):
        size = texture_size(ga, m)
        ma, mb = material_maps(ga, m, size), material_maps(gb, same[m], size)
        ma["base_color"] = np.clip(to_srgb(w * to_linear(ma["base_color"]) + (1 - w) * to_linear(mb["base_color"])), 0, 1)
        ga.set_pbr_textures(m, *to_gltf_images(ma))
    return ga
