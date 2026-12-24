"""
Rendering with the TRELLIS.2 PBR renderer, with base color / roughness / metallic only (no normal, emissive or
occlusion maps), so differences come from the estimated channels alone:

  * relighting under HDR environment maps from held-out views (the relighting evaluation and the figures),
  * the unlit render of a baked asset, the conditioning image of TRELLIS.2 (its baked texture exactly as a viewer
    shows it: the only image a user with just the baked mesh has),
  * the unshaded material channels (figures).
"""
import glob
import os

import numpy as np
import OpenEXR
import torch
from PIL import Image

from trellis2.renderers import EnvMap, PbrMeshRenderer
from trellis2.representations.mesh import MeshWithPbrMaterial, PbrMaterial, Texture
from trellis2.utils.render_utils import yaw_pitch_r_fov_to_extrinsics_intrinsics

from .gltf import Glb
from .materials import material_maps, texture_size
from .paths import ENV_MAPS
from .uv import TrellisFrame

# Relighting setup of the evaluation
EVAL_ENV_MAPS = sorted(glob.glob(os.path.join(ENV_MAPS, "eval", "*.exr")))  # none of them is used to create the dataset
# Every eval env map is scaled to this mean luminance, so a dim map (e.g. a night sky) does not
# render nearly black and hide material errors. None keeps each map's own brightness.
ENV_MAP_MEAN_LUMINANCE = 1.0
NUM_VIEWS = 8
RESOLUTION = 512
# Conditioning view: three-quarter view from above, similar to the dataset renderings. TRELLIS.2 crops the
# conditioning image to the object, so only the direction matters, not the distance.
COND_YAW_DEG = 45.0
COND_PITCH_DEG = 25.0


def _smooth_normals(prim, frame: TrellisFrame) -> np.ndarray:
    """Per-vertex normals in TRELLIS space: the primitive's glTF NORMAL attribute (as the bakes were shaded), or
    area-weighted face normals if it has none."""
    if prim.normals is not None:
        n = prim.normals
    else:
        v, f = prim.positions, prim.faces
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # length = 2 x area
        n = np.zeros_like(v)
        for k in range(3):
            np.add.at(n, f[:, k], fn)
    n = np.stack([n[:, 0], -n[:, 2], n[:, 1]], axis=1)  # the rotation of TrellisFrame (uniform scale drops out)
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def render_mesh(glb: Glb, frame: TrellisFrame, constants: dict[str, float] | None = None,
                device="cuda", smooth_normals: bool = True) -> MeshWithPbrMaterial:
    """GLB -> MeshWithPbrMaterial (base color / roughness / metallic) in TRELLIS space. With smooth_normals (default)
    the renderer shades with the interpolated vertex normals of the GLB instead of flat face normals."""
    prims = glb.world_primitives()
    materials = []
    for mi in range(len(glb.json.get("materials", []))):
        size = texture_size(glb, mi)
        maps = material_maps(glb, mi, size, constants)
        to_tex = lambda a: Texture(torch.from_numpy(np.ascontiguousarray(a)).float().reshape(size[1], size[0], -1).to(device))
        materials.append(PbrMaterial(
            base_color_texture=to_tex(maps["base_color"]),
            roughness_texture=to_tex(maps["roughness"]),
            metallic_texture=to_tex(maps["metallic"]),
        ).to(device))
    default = len(materials)
    materials.append(PbrMaterial(base_color_factor=[0.8, 0.8, 0.8], metallic_factor=0.0, roughness_factor=0.5).to(device))

    vertices, faces, material_ids, uv_coords, offset = [], [], [], [], 0
    for p in prims:
        vertices.append(frame(p.positions))
        faces.append(p.faces + offset)
        material_ids.append(np.full(len(p.faces), default if p.material is None else p.material))
        uv_coords.append(p.uvs[p.faces] if p.uvs is not None else np.zeros((len(p.faces), 3, 2)))
        offset += len(p.positions)
    t = lambda a, dt: torch.from_numpy(np.concatenate(a)).to(device=device, dtype=dt)
    mesh = MeshWithPbrMaterial(
        vertices=t(vertices, torch.float32),
        faces=t(faces, torch.int32),
        material_ids=t(material_ids, torch.long),
        uv_coords=t(uv_coords, torch.float32),
        materials=materials,
    )
    if smooth_normals:
        mesh.vertex_normals = t([_smooth_normals(p, frame) for p in prims], torch.float32)
    return mesh


def load_envmap(path: str, mean_luminance: float | None = None, device="cuda") -> EnvMap:
    """
    Equirectangular HDR env map. With `mean_luminance`, the map is scaled so its solid-angle
    weighted mean luminance equals that value (same exposure for bright and dim maps).
    """
    with OpenEXR.File(path) as f:
        channels = f.channels()
        if "RGBA" in channels or "RGB" in channels:
            px = channels["RGBA" if "RGBA" in channels else "RGB"].pixels[..., :3]
        else:
            px = np.stack([channels[c].pixels for c in "RGB"], -1)
    px = np.ascontiguousarray(px, dtype=np.float32)
    if mean_luminance is not None:
        lum = px.astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722])
        rows = px.shape[0]
        solid_angle = np.cos((np.arange(rows) + 0.5) / rows * np.pi - np.pi / 2)[:, None]  # per-row weight
        px *= mean_luminance / ((lum * solid_angle).sum() / (solid_angle.sum() * px.shape[1]))
    return EnvMap(torch.from_numpy(px).to(device))


def held_out_cameras(num_views: int = 8, radius: float = 2.0, fov: float = 40.0):
    """Evenly spaced yaws (offset half a step from 0) at alternating 15/35 degree elevation."""
    yaws = [(i + 0.5) * 2 * np.pi / num_views for i in range(num_views)]
    pitches = [np.deg2rad(15 if i % 2 == 0 else 35) for i in range(num_views)]
    return yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitches, radius, fov)


@torch.no_grad()
def render_relit(mesh, envmaps: dict[str, EnvMap], cameras, resolution=512, ssaa=2, seed=0):
    """
    Returns {env name: (N, 3, H, W) tone-mapped renders in [0, 1]}, and (N, H, W) object masks.
    The renderer's SSAO draws random samples; they are seeded per view, so renders are
    reproducible and every mesh rendered from a view gets the same SSAO noise.
    """
    renderer = PbrMeshRenderer({"resolution": resolution, "near": 1, "far": 100, "ssaa": ssaa, "peel_layers": 1})
    out = {k: [] for k in envmaps}
    masks = []
    for view, (extr, intr) in enumerate(zip(*cameras)):
        with torch.random.fork_rng(devices=[extr.device] if extr.is_cuda else []):
            torch.manual_seed(seed + view)
            res = renderer.render(mesh, extr, intr, envmap=envmaps)
        for k in envmaps:
            out[k].append(res[f"shaded_{k}"])
        masks.append(res["mask"])
    return {k: torch.stack(v) for k, v in out.items()}, torch.stack(masks)


def held_out_camera(view: int, num_views: int = NUM_VIEWS):
    """One view of held_out_cameras as a (extrinsics, intrinsics) pair of one-element lists, and its yaw / pitch
    in degrees (for the unlit render from the same direction)."""
    extr, intr = held_out_cameras(num_views)
    return ([extr[view]], [intr[view]]), ((view + 0.5) * 360 / num_views, 15 if view % 2 == 0 else 35)


def _unused_light():
    return EnvMap(torch.ones(64, 128, 3, device="cuda"))  # required by the renderer; unshaded channels ignore it


@torch.no_grad()
def render_unlit(glb: Glb, frame: TrellisFrame, yaw_deg: float = COND_YAW_DEG, pitch_deg: float = COND_PITCH_DEG,
                 resolution: int = 1024, ssaa: int = 2) -> Image.Image:
    """RGBA image of the asset's base color texture without any shading (alpha = coverage)."""
    extr, intr = yaw_pitch_r_fov_to_extrinsics_intrinsics([np.deg2rad(yaw_deg)], [np.deg2rad(pitch_deg)], 2.0, 40.0)
    renderer = PbrMeshRenderer({"resolution": resolution, "near": 1, "far": 100, "ssaa": ssaa, "peel_layers": 1})
    res = renderer.render(render_mesh(glb, frame), extr[0], intr[0], envmap=_unused_light())
    rgb = res.base_color.permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    alpha = res.mask.reshape(rgb.shape[:2]).clamp(0, 1).cpu().numpy()
    return Image.fromarray((np.dstack([rgb, alpha]) * 255 + 0.5).astype(np.uint8), "RGBA")


@torch.no_grad()
def render_materials(glb: Glb, frame: TrellisFrame, extr, intr, resolution, constants=None):
    """{channel: (H, W, 3) in [0, 1]} of base color, roughness and metallic, unshaded, and the coverage mask (H, W)."""
    renderer = PbrMeshRenderer({"resolution": resolution, "near": 1, "far": 100, "ssaa": 2, "peel_layers": 1})
    r = renderer.render(render_mesh(glb, frame, constants), extr, intr, envmap=_unused_light())
    mask = r.mask.reshape(resolution, resolution).clamp(0, 1).cpu().numpy()
    out = {"base_color": r.base_color.permute(1, 2, 0).clamp(0, 1).cpu().numpy()}
    for ch in ("roughness", "metallic"):
        x = r[ch].reshape(resolution, resolution).clamp(0, 1).cpu().numpy()
        out[ch] = np.repeat(x[..., None], 3, -1)
    return out, mask
