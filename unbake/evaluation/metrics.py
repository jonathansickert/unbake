"""
Metrics of estimated PBR materials against the ground truth.

  * UV space: per-channel MAE / PSNR (base color, roughness, metallic) between textures that
    share the same UV layout. Texels are weighted by the surface area they cover, so results are
    averages over the surface rather than over the (unevenly packed) atlas.
  * Images: LPIPS (perceptual), PSNR, SSIM and MAE of relit renders (see unbake/render.py).
"""
import numpy as np
import torch

from ..gltf import Glb
from ..materials import match_materials, material_maps
from ..uv import uv_surface_weights

CHANNELS = ("base_color", "roughness", "metallic")

# ------------------------------------------------------------------ UV-space metrics
def uv_metrics(gt: Glb, pred: Glb, pred_constants: dict[str, float] | None = None) -> dict[str, dict[str, float]]:
    """
    Surface-area-weighted MAE, MSE and PSNR per channel. Requires both assets to use the same
    geometry and UV layout (checked by match_materials); mesh names and order may differ.
    Primitives without a material are skipped.
    """
    gt_prims = gt.world_primitives()
    material_map = match_materials(gt, pred)
    err_sum = {c: 0.0 for c in CHANNELS}
    sq_sum = {c: 0.0 for c in CHANNELS}
    weight_sum = 0.0

    for material, pred_material in material_map.items():
        group = [p for p in gt_prims if p.material == material]
        img = gt.material_base_color_image(material)
        size = gt.image(img).size if img is not None else (1024, 1024)
        weights = uv_surface_weights(group, size)
        gt_maps = material_maps(gt, material, size)
        pred_maps = material_maps(pred, pred_material, size, pred_constants)  # resampled to the gt texture size
        for c in CHANNELS:
            diff = pred_maps[c] - gt_maps[c]
            if diff.ndim == 3:  # base color: average over RGB
                err, sq = np.abs(diff).mean(-1), (diff ** 2).mean(-1)
            else:
                err, sq = np.abs(diff), diff ** 2
            err_sum[c] += float((err * weights).sum())
            sq_sum[c] += float((sq * weights).sum())
        weight_sum += float(weights.sum())

    return {c: {"MAE": err_sum[c] / weight_sum, "MSE": sq_sum[c] / weight_sum, "PSNR": _psnr(sq_sum[c] / weight_sum)}
            for c in CHANNELS}


def _psnr(mse: float) -> float:
    return float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))


# ------------------------------------------------------------------ image metrics
class RenderMetrics:
    def __init__(self, device="cuda"):
        import lpips
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
        """pred, gt: (N, 3, H, W) in [0, 1]; mask: (N, H, W). Pixel metrics use object pixels only."""
        import kornia
        m = (mask > 0.5).float()[:, None]
        n = m.sum() * 3
        mae = ((pred - gt).abs() * m).sum() / n
        mse = (((pred - gt) ** 2) * m).sum() / n
        ssim_map = kornia.metrics.ssim(pred, gt, window_size=11)
        ssim = (ssim_map * m).sum() / n
        lp = self.lpips(pred * 2 - 1, gt * 2 - 1).mean()  # full frame (identical black background)
        return {"LPIPS": float(lp), "PSNR": _psnr(float(mse)), "SSIM": float(ssim), "MAE": float(mae)}
