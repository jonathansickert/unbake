Results on the 30-object dataset (30 objects x 8 lightings = 240 inputs), evaluated with `unbake.evaluation`
(UV metrics area-weighted; relighting under 3 held-out HDRIs x 8 views; SI-MAE = scale-invariant base color MAE
with one scale per channel, from `unbake.evaluation.diagnostics`).

| method | base color | SI-MAE | rough. | metal. | relit PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|---|---|
| input as albedo | 0.197 | 0.150 | 0.243 | 0.317 | 16.48 | 0.787 | 0.052 |
| SH shading division (no learned prior) | 0.180 | 0.104 | 0.243 | 0.317 | 17.17 | 0.794 | 0.051 |
| TRELLIS.2, unguided | 0.140 | 0.088 | 0.359 | 0.333 | 14.97 | 0.646 | 0.069 |
| guidance with 2D prior (`guided_dataset` defaults) | 0.128 | 0.078 | 0.257 | 0.278 | 17.42 | 0.751 | 0.059 |
| 3 unguided seeds + de-lighting + fused 2D r/m | 0.138 | 0.078 | 0.191 | 0.267 | 17.82 | 0.793 | 0.051 |
| 3 guided seeds + de-lighting + fused 2D r/m | **0.125** | **0.069** | **0.191** | **0.267** | **18.38** | **0.815** | **0.047** |
| ground truth through the texture VAE | 0.013 | 0.013 | 0.014 | 0.011 | 43.46 | 0.991 | 0.003 |

Guided seeds: rebake loss with visibility, no 2D prior (`--beta 0`), step size shrinking with the posterior variance
(`--lr-schedule nu`), seeds 42 / 1 / 2. De-lighting: `unbake.delight` on the seed ensemble (`unbake.ensemble`). Fused
2D r/m: 16-view SuperMat predictions fused per texel (`unbake.hybrid_prior`).

- `final/`: all methods with 3 seeds; `compare.md`, `tables.tex`, and `diagnostics.txt` with per-object differences
  (bootstrap interval, Wilcoxon p over the 30 objects). Folder names: `guided_nu_delight+sm16_rm` is the full method,
  `trellis_ensemble_delight+sm16_rm` the same post-processing on unguided seeds, `_cal` adds `unbake.calibrate`.
- `seed42/`: single-seed variants (`guided_nu+sm16_rm`: guidance + fused r/m; `guided_nu_delight1+sm16_rm`: + de-lighting).
- `simple_baselines/`: `unbake.baselines.simple_delight` (ambient occlusion, SH shading, retinex), no learned prior.
- `calibration/`: roughness / metallic calibration (`unbake.rm_calibration`: thresholding metallic gives 0.321 and
  shrinking roughness 0.202, both worse than the fused maps as they are, 0.267 / 0.191) and the learned brightness
  estimator (`unbake.learned_brightness`: removes the mean brightness bias but raises the base color MAE,
  0.127 -> 0.133).
- `final_v11/blend_weight/`: base color of UnBake and SuperMat averaged per texel in linear color, weight w for UnBake
  (roughness / metallic from UnBake): `python unbake/blend.py --a <unbake> --b <supermat> --w <w> --output <out>` for
  w = 0, 0.25, 0.5, 0.75, 1.
- `final_v11/seed_count/`: ensemble of 1, 2 and 3 guided seeds (42; 42, 1; 42, 1, 2) with `unbake.ensemble --const-rm`
  and `unbake.delight`, folders `seeds{1,2,3}_delight` (UV metrics only; roughness / metallic are constants here).
