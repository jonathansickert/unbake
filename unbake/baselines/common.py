"""
Shared by the baselines: the writer of their textured.glb (input geometry and UVs, new PBR materials) and texture
helpers. The asset loader (load_parts) is in unbake/views.py, the prediction layout in unbake/predictions.py.
"""
import cv2
import numpy as np
import torch
import trimesh
from PIL import Image

from ..uv import rasterize_uv




@torch.no_grad()
def uv_coverage(uv, faces, h, w):
    """(h, w) bool: texels covered by the UV layout (trimesh UVs). Each triangle is shifted into
    the unit tile by the floor of its centroid (glTF repeat wrapping)."""
    uv_tri = uv[faces].astype(np.float32)
    uv_tri = uv_tri - np.floor(uv_tri.mean(1, keepdims=True))
    uv_gltf = np.stack([uv_tri[..., 0], 1 - uv_tri[..., 1]], -1).reshape(-1, 2)  # glTF: v down
    rast, _ = rasterize_uv(uv_gltf, np.arange(len(uv_gltf)).reshape(-1, 3), (w, h))
    return (rast[0, ..., 3] > 0).cpu().numpy()


def to_u8(x):
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def dilate(img_u8, mask):
    """Fill texels outside the UV islands so that the GLB has no dark seams."""
    return cv2.inpaint(img_u8, (~mask).astype(np.uint8), 3, cv2.INPAINT_TELEA)


def pbr_material(base_color_u8, roughness_u8, metallic_u8, known=None):
    """glTF PBR material from uint8 maps; texels outside `known` (bool mask) are filled by dilation."""
    fill = (lambda img: dilate(img, known)) if known is not None and known.any() else (lambda img: img)
    rough, metal = fill(roughness_u8), fill(metallic_u8)
    return trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(fill(base_color_u8)),
        metallicRoughnessTexture=Image.fromarray(np.stack([np.zeros_like(rough), rough, metal], -1)),
        metallicFactor=1.0, roughnessFactor=1.0, doubleSided=True)


def export_textured_glb(parts, material_of, path):
    """Input geometry and UVs with new materials; material_of(part) -> PBRMaterial."""
    meshes = []
    for p in parts:
        mesh = p["mesh"].copy()
        mesh.visual = trimesh.visual.TextureVisuals(uv=p["uv"], material=material_of(p))
        meshes.append(mesh)
    trimesh.Scene(meshes).export(path)
