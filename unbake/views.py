"""
Orthographic views of an asset's baked texture, shared by SuperMat (baseline and single-view predictions), the
visibility test of the rebake model and the fusion of per-view predictions: the asset as trimesh parts, the
camera conventions, unlit renders with depth maps, and Fibonacci view sets.
"""
import hashlib
import math

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F
import trimesh

from .uv import TrellisFrame, to_trellis

# camera positions / up vectors of SuperMat's 6-view example (Z up, Blender camera convention)
VIEWS = [((0, -1, 0), (0, 0, 1)), ((1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1)),
         ((-1, 0, 0), (0, 0, 1)), ((0, 0, 1), (0, -1, 0)), ((0, 0, -1), (0, 1, 0))]
EXTENT = 0.9  # object size in the orthographic frame [-0.5, 0.5] (as in the example renders)


def load_parts(path):
    """Load an asset as a list of parts (scene transforms applied), each with its own
    UVs (trimesh convention: v up) and base-color texture."""
    scene = trimesh.load(path, force="scene", process=False)
    parts = []
    for node in scene.graph.nodes_geometry:
        transform, gname = scene.graph[node]
        geom = scene.geometry[gname]
        if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
            continue
        geom = geom.copy()
        geom.apply_transform(transform)
        uv = getattr(geom.visual, "uv", None)
        if uv is None or len(uv) != len(geom.vertices):
            raise ValueError(f"{path}: part {gname} has no per-vertex UVs")
        tex = base_color_texture(geom.visual)
        parts.append({"name": gname, "mesh": geom, "uv": np.asarray(uv, dtype=np.float32), "texture": tex,
                      "tex_key": hashlib.md5(tex.tobytes()).hexdigest() + str(tex.shape)})
    if not parts:
        raise ValueError(f"{path}: no triangle meshes found")
    return parts


def base_color_texture(visual):
    """Baked texture as float RGB in [0, 1] (texture space, i.e. sRGB-encoded); a 1x1
    image if the material only has a constant color."""
    mat = getattr(visual, "material", None)
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    factor = getattr(mat, "baseColorFactor", None)
    factor = np.ones(3, dtype=np.float32) if factor is None else np.asarray(factor[:3], dtype=np.float32) / 255
    if img is None:
        return factor[None, None].astype(np.float32)
    return (np.asarray(img.convert("RGB"), dtype=np.float32) / 255 * factor).astype(np.float32)


def normalization(vertices):
    """(center, scale) of the TRELLIS.2 space, as Trellis2TexturingPipeline.preprocess_mesh."""
    frame = TrellisFrame(vertices)
    return frame.center, frame.scale


def normalize(vertices, center, scale):
    """Into TRELLIS space: unit cube around the origin, Z up (glTF is Y up)."""
    return to_trellis(vertices, center, scale).astype(np.float32)


def fibonacci_views(n):
    """(camera position, up) pairs on the unit sphere (Z up)."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    phi = math.pi * (3 - math.sqrt(5)) * i
    r = np.sqrt(1 - z * z)
    pos = np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)
    return [(tuple(p), (0, 1, 0) if abs(p[2]) > 0.95 else (0, 0, 1)) for p in pos]


def view_parts(input_path):
    parts = load_parts(input_path)
    center, scale = normalization(np.concatenate([p["mesh"].vertices for p in parts]))
    return [{"v": normalize(np.asarray(p["mesh"].vertices), center, scale) * EXTENT,
             "f": np.asarray(p["mesh"].faces, np.int64), "uv": p["uv"], "texture": p["texture"]} for p in parts]

def c2w_matrix(pos, up):
    z = np.asarray(pos, np.float64)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, y, z, pos
    return m


def to_view(points, c2w):
    """Camera-space x, y and depth (distance in front of the camera)."""
    w2c = torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=points.device)
    pc = points @ w2c[:3, :3].T + w2c[:3, 3]
    return pc[:, 0], pc[:, 1], -pc[:, 2]


@torch.no_grad()
def render_ortho(parts_view, size, views=VIEWS):
    """RGBA renders of the baked texture and camera-space depth maps for the given (position, up) views
    (default: SuperMat's 6 views)."""
    verts, faces, uvs, face_part, off = [], [], [], [], 0
    for k, p in enumerate(parts_view):
        verts.append(p["v"]); uvs.append(p["uv"]); faces.append(p["f"] + off)
        face_part.append(np.full(len(p["f"]), k)); off += len(p["v"])
    v = torch.tensor(np.concatenate(verts), device="cuda")
    f = torch.tensor(np.concatenate(faces), dtype=torch.int32, device="cuda")
    uv = torch.tensor(np.concatenate(uvs), device="cuda")
    face_part = torch.tensor(np.concatenate(face_part), device="cuda")
    ctx = dr.RasterizeCudaContext()
    images, depths = [], []
    for pos, up in views:
        c2w = c2w_matrix(pos, up)
        x, y, d = to_view(v, c2w)
        clip = torch.stack([x / 0.5, y / 0.5, d - 1.0, torch.ones_like(d)], -1)[None]
        rast, _ = dr.rasterize(ctx, clip, f, (size, size))
        tri = rast[0, ..., 3].long() - 1
        uv_px = dr.interpolate(uv[None], rast, f)[0][0]
        depth = dr.interpolate(d[None, :, None].contiguous(), rast, f)[0][0, ..., 0]
        rgb = torch.zeros(size, size, 3, device="cuda")
        for k, p in enumerate(parts_view):
            m = (tri >= 0) & (face_part[tri.clamp(min=0)] == k)
            if not m.any():
                continue
            tex = torch.tensor(p["texture"], device="cuda").permute(2, 0, 1)[None]
            uv_m = uv_px[m] % 1
            grid = torch.stack([uv_m[:, 0] * 2 - 1, (1 - uv_m[:, 1]) * 2 - 1], -1)[None, None]
            rgb[m] = F.grid_sample(tex, grid, mode="bilinear", align_corners=False)[0, :, 0].T
        alpha = (tri >= 0).float()
        depth = torch.where(tri >= 0, depth, torch.full_like(depth, 1e9))
        images.append(torch.cat([rgb, alpha[..., None]], -1).flip(0))  # GL rows are bottom-up
        depths.append(depth.flip(0))
    return images, depths
