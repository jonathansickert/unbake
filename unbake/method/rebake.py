"""
The rebake model: the baked texture explained as base color times Lambertian shading under order-2 spherical
harmonics (SH) lighting, with visibility.

The observed (baked) color o_i of each voxel of the TRELLIS.2 grid is modeled as

    o_i = c_i * (t_i^T L),    t_i = 4pi/K sum_d V_i(d) max(0, n_i . d) Y(d)

with the base color c_i, SH lighting L (9 x 3) and the transfer t_i. V_i(d) is 1 where voxel i sees direction d
unoccluded, from orthographic shadow maps of the whole mesh in K directions, so baked shadows and occlusion can be
explained by the lighting instead of the base color. The observations are the baked texture sampled at the surface
points of a UV rasterization at 4x the texture size (bilinear), averaged per voxel. Colors are compared in linear
space (sRGB ~ x^2.2).

Rebake fits L by least squares (c_i detached) and returns the Huber loss of the rebaked colors; the guided sampler
(sampling.py) corrects TRELLIS.2's clean-latent estimate with its gradient. delight.py uses the same model at
texture resolution.
"""
import math

import numpy as np
import nvdiffrast.torch as dr
import torch
import torch.nn.functional as F

from unbake.gltf import Glb
from unbake.materials import material_maps, texture_size
from unbake.uv import PBR_LAYOUT, TrellisFrame, merge, rasterize_uv
from unbake.views import c2w_matrix, to_view

GAMMA = 2.2
SUPERSAMPLE = 4      # UV rasterization density of the observations (x texture size)
VIS_DIRS = 256       # visibility directions
VIS_RES = 2048       # shadow map resolution
HUBER_DELTA = 0.05
RIDGE = 1e-4


def sh9(n: torch.Tensor) -> torch.Tensor:
    """Real SH basis up to order 2 at unit directions n (N, 3) -> (N, 9)."""
    x, y, z = n.unbind(-1)
    return torch.stack([
        torch.full_like(x, 0.282095),
        0.488603 * y, 0.488603 * z, 0.488603 * x,
        1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1), 1.092548 * x * z, 0.546274 * (x * x - y * y),
    ], -1)


def fibonacci_dirs(n):
    i = torch.arange(n, dtype=torch.float32) + 0.5
    z = 1 - 2 * i / n
    phi = math.pi * (3 - math.sqrt(5)) * i
    r = (1 - z * z).sqrt()
    return torch.stack([r * phi.cos(), r * phi.sin(), z], -1)


@torch.no_grad()
def visibility_transfer(centers, normals, positions, faces, resolution, num_dirs=VIS_DIRS, map_res=VIS_RES,
                        half_extent=0.9):
    """
    SH transfer of the cosine-weighted visibility per point (M, 9): 4pi/K sum_d V(x, d) max(0, n . d) Y(d), and the
    unoccluded fraction of each point's hemisphere (M,). V from an orthographic depth map of the mesh per direction
    (TRELLIS space, object within radius 0.87); points are offset along the normal by 1.5 voxels against
    self-shadowing.
    """
    ctx = dr.RasterizeCudaContext()
    v = torch.as_tensor(positions, dtype=torch.float32, device="cuda")
    f = torch.as_tensor(faces, dtype=torch.int32, device="cuda")
    p = centers + normals * (1.5 / resolution)
    tol = 2 * (2 * half_extent / map_res)
    dirs = fibonacci_dirs(num_dirs)
    T = torch.zeros(len(p), 9, device="cuda")
    unoccluded = torch.zeros(len(p), device="cuda")
    hemisphere = torch.zeros(len(p), device="cuda")  # directions above each point's tangent plane
    for d in dirs:
        dn = d.numpy().astype(np.float64)
        c2w = c2w_matrix(dn, (0, 1, 0) if abs(dn[2]) > 0.95 else (0, 0, 1))
        x, y, dep = to_view(v, c2w)
        clip = torch.stack([x / half_extent, y / half_extent, dep - 1, torch.ones_like(dep)], -1)[None].contiguous()
        rast, _ = dr.rasterize(ctx, clip, f, (map_res, map_res))
        dmap = dr.interpolate(dep[None, :, None].contiguous(), rast, f)[0][0, ..., 0]
        dmap = torch.where(rast[0, ..., 3] > 0, dmap, torch.full_like(dmap, 1e9))
        xp, yp, dp = to_view(p, c2w)
        px = ((xp / half_extent + 1) / 2 * map_res).long().clamp(0, map_res - 1)
        py = ((yp / half_extent + 1) / 2 * map_res).long().clamp(0, map_res - 1)  # GL rows bottom-up, as rasterized
        vis = (dp <= dmap[py, px] + tol).float()
        cos = (normals @ d.cuda()).clamp(min=0)
        T += (vis * cos)[:, None] * sh9(d.cuda()[None])
        unoccluded += vis * (cos > 0)
        hemisphere += cos > 0  # accumulated here: a (points x directions) matrix needs >12 GB for dense meshes
    return T * (4 * math.pi / num_dirs), unoccluded / hemisphere.clamp(min=1)


def frame_normals(n: np.ndarray) -> np.ndarray:
    """World-space (glTF Y-up) normals -> TRELLIS space: the rotation of to_trellis (uniform scale drops out)."""
    return np.stack([n[:, 0], -n[:, 2], n[:, 1]], axis=1).astype(np.float32)


@torch.no_grad()
def voxel_observations(glb: Glb, frame: TrellisFrame, resolution: int):
    """
    Observed baked color (linear) and surface normal per voxel of the `resolution` grid, averaged over the surface
    samples (UV rasterization at SUPERSAMPLE x texture size, texture sampled bilinearly) that fall into the voxel.
    Normals interpolate the mesh's vertex normals (glTF NORMAL; the baked texture was shaded with them), or are flat
    triangle normals for primitives without NORMAL.
    Returns {keys (M,) sorted, colors (M, 3), transfer (M, 9), centers (M, 3) and normals (M, 3) in TRELLIS
    space, visible_fraction (M,)}.
    """
    keys, cols, nrms = [], [], []
    prims = glb.world_primitives()
    for material in sorted({p.material for p in prims if p.material is not None}):
        group = [p for p in prims if p.material == material]
        size = texture_size(glb, material)
        tex = torch.from_numpy(material_maps(glb, material, size)["base_color"]).cuda()  # (H, W, 3) sRGB
        positions, uvs, faces = merge(group, frame)
        rast, faces_t = rasterize_uv(uvs, faces, (size[0] * SUPERSAMPLE, size[1] * SUPERSAMPLE))
        tri = rast[0, ..., 3].long() - 1
        mask = tri >= 0
        pos_t = torch.from_numpy(positions).cuda()
        p0, p1, p2 = (pos_t[faces_t[:, k].long()] for k in range(3))
        face_n = F.normalize(torch.cross(p1 - p0, p2 - p0, dim=-1), dim=-1)
        texel_pos = dr.interpolate(pos_t[None], rast, faces_t)[0][0][mask]
        if all(p.normals is not None for p in group):
            vn = torch.from_numpy(np.concatenate([frame_normals(p.normals) for p in group])).float().cuda()
            sample_n = F.normalize(dr.interpolate(vn[None], rast, faces_t)[0][0][mask], dim=-1)
            # keep the winding's orientation (flipped vertex normals would point inside)
            sample_n = torch.where((sample_n * face_n[tri[mask]]).sum(-1, keepdim=True) < 0, -sample_n, sample_n)
        else:
            sample_n = face_n[tri[mask]]
        uv = dr.interpolate(torch.from_numpy(uvs).cuda()[None], rast, faces_t)[0][0][mask] % 1  # glTF repeat
        color = F.grid_sample(tex.permute(2, 0, 1)[None], (uv * 2 - 1)[None, None], mode="bilinear",
                              padding_mode="border", align_corners=False)[0, :, 0].T  # texel centers: exact at 1x
        ijk = ((texel_pos + 0.5) * resolution).floor().long().clamp(0, resolution - 1)
        keys.append((ijk[:, 0] * resolution + ijk[:, 1]) * resolution + ijk[:, 2])
        cols.append(color.clamp(0, 1) ** GAMMA)
        nrms.append(sample_n)
    keys, cols, nrms = torch.cat(keys), torch.cat(cols), torch.cat(nrms)
    uniq, inv = torch.unique(keys, return_inverse=True)
    count = torch.zeros(len(uniq), device="cuda").index_add_(0, inv, torch.ones_like(keys, dtype=torch.float32))
    col = torch.zeros(len(uniq), 3, device="cuda").index_add_(0, inv, cols) / count[:, None]
    nsum = torch.zeros(len(uniq), 3, device="cuda").index_add_(0, inv, nrms)
    coherent = nsum.norm(dim=-1) > 0.5 * count  # drop voxels with opposing surfaces (thin parts)
    n = F.normalize(nsum, dim=-1)
    keep, n = uniq[coherent], n[coherent]
    ijk = torch.stack([keep // resolution ** 2, keep // resolution % resolution, keep % resolution], -1)
    centers = (ijk.float() + 0.5) / resolution - 0.5
    positions, _, faces = merge(prims, frame)
    transfer, visible = visibility_transfer(centers, n, positions, faces, resolution)
    return {"keys": keep, "colors": col[coherent], "centers": centers, "normals": n,
            "transfer": transfer, "visible_fraction": visible}


def fit_light(albedo, transfer, observed, ridge=RIDGE):
    """SH lighting (9, 3) by ridge least squares per channel: min || (c_k * T) L_k - o_k ||^2."""
    light = []
    for ch in range(3):
        A = albedo[:, ch:ch + 1] * transfer
        light.append(torch.linalg.solve(A.T @ A + ridge * len(A) * torch.eye(9, device=A.device), A.T @ observed[:, ch]))
    return torch.stack(light, -1)


class Rebake:
    """Rebake loss of decoded voxels against the observations; the lighting is refit at every call."""

    def __init__(self, obs, resolution, huber_delta=HUBER_DELTA, ridge=RIDGE):
        self.keys, self.colors, self.transfer = obs["keys"], obs["colors"], obs["transfer"]
        self.resolution, self.delta, self.ridge = resolution, huber_delta, ridge
        self.light = None

    def match(self, coords):
        """Indices of the decoded voxels that are observed, and of their observations."""
        r = self.resolution
        k = (coords[:, 1].long() * r + coords[:, 2].long()) * r + coords[:, 3].long()
        pos = torch.searchsorted(self.keys, k).clamp(max=len(self.keys) - 1)
        hit = self.keys[pos] == k
        return hit.nonzero()[:, 0], pos[hit]

    def __call__(self, pbr):
        """pbr: decoded SparseTensor, feats in [0, 1]. Returns (loss, stats)."""
        dec_idx, obs_idx = self.match(pbr.coords)
        c = pbr.feats[dec_idx, PBR_LAYOUT["base_color"]].float().clamp(1e-4, 1) ** GAMMA
        T, o = self.transfer[obs_idx], self.colors[obs_idx]
        with torch.no_grad():
            self.light = fit_light(c.detach(), T, o, self.ridge)
        pred = c * (T @ self.light).clamp(min=0)
        loss = F.huber_loss(pred, o, delta=self.delta)
        stats = {"matched": len(dec_idx) / max(len(pbr.feats), 1), "mae": (pred - o).abs().mean().item(),
                 "rebake": loss.item()}
        return loss, stats
