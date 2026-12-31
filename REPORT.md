# UnBake final run

The frozen method, its baselines and ablations on two evaluation sets: **Objaverse** (100 objects, done) and **DTC**
(100 objects, running). Full tables are in the statistics file next to this report.

## Summary

**Objaverse.** **Does UnBake add anything to SuperMat? Confirmed.** `unbake` beats `supermat_fused_rm` (the same
roughness/metallic, SuperMat's base color) on base color MAE by 0.016 and on relit PSNR by 0.74 dB (Holm p = 4e-9 and
3e-8, n = 100 objects). **Does the guidance matter? Confirmed.** `unbake` beats `unbake_unguided` on base color MAE by
0.0046 (Holm p = 3e-6) and on relit PSNR by 0.18 dB (Holm p = 0.01). The 75 objects never used in earlier experiments
point the same way. Material Anything, a secondary baseline outside these tests, is far behind `unbake` on every metric.

**DTC.** Running; results follow when all batches are done.

## Setup (both sets)

- **Inputs.** 100 objects per set, each baked under 8 lights; every object gets 4 of them, chosen so that every light
  is used exactly 50 times per set (400 inputs per set). Both sets use the same 8 baking lights.
- **Metrics.** UV maps: MAE of base color, roughness and metallic against the ground-truth PBR maps; "si3" is the base
  color MAE after a per-channel scale fit, i.e. with overall brightness corrected. Relit renders: PSNR, SSIM and LPIPS
  under 3 held-out environment maps that are not among the baking lights, the same 3 for both sets.
- **Unit and tests.** Each object is one unit: its 4 bakes are averaged first. Two pre-registered primary questions,
  each tested on base color MAE and relit PSNR with a per-object Wilcoxon signed-rank test, Holm-corrected over the 4
  tests: `unbake` vs `supermat_fused_rm` (does UnBake add anything to SuperMat?) and `unbake` vs `unbake_unguided` (does
  the guidance matter?). A question is confirmed if both means favor `unbake` and at least one corrected p < 0.05.
  Everything else is secondary and uncorrected. Objects used in earlier experiments are also reported separately.
- **Methods.** 12 variants: the method `unbake`, its ablations, TRELLIS.2 unguided and SuperMat, scored together with
  input-as-albedo as a trivial baseline. Material Anything is a secondary baseline, run separately (Objaverse only).

## Objaverse

### Results

Lower is better for MAE and LPIPS, higher for PSNR and SSIM.

| Method | BC MAE ↓ | BC si3 ↓ | Rough. MAE ↓ | Metal. MAE ↓ | Relit PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|---|---|
| input as albedo | 0.1822 | 0.1417 | 0.2118 | 0.3824 | 16.53 | 0.7865 | 0.0472 |
| TRELLIS.2 (unguided, 1024) | 0.1394 | 0.0926 | 0.4391 | 0.4073 | 15.11 | 0.6312 | 0.0707 |
| SuperMat | 0.1262 | 0.0767 | 0.2255 | 0.3189 | 18.00 | 0.7736 | 0.0498 |
| Material Anything † | 0.1726 | 0.1047 | 0.2614 | 0.5039 | 15.09 | 0.6704 | 0.0656 |
| `supermat_fused_rm` | 0.1262 | 0.0767 | **0.1991** | **0.3076** | 18.29 | 0.7885 | 0.0473 |
| `unbake_unguided` | 0.1146 | 0.0662 | **0.1991** | **0.3076** | 18.86 | 0.8179 | 0.0409 |
| `unbake_no_blend` | 0.1197 | 0.0725 | **0.1991** | **0.3076** | 18.56 | 0.8173 | 0.0417 |
| **`unbake`** | **0.1100** | **0.0626** | **0.1991** | **0.3076** | **19.04** | **0.8272** | **0.0390** |

† Over the 98 objects Material Anything could process (392 inputs); every other row is over all 100 (see below).

### Primary tests

Difference = method − `unbake` (positive MAE or negative PSNR: `unbake` is better).

| Comparison | Metric | All objects (n = 100): diff [95% CI], Holm p, method better | New objects only (n = 75) |
|---|---|---|---|
| `supermat_fused_rm` | BC MAE | +0.0162 [+0.011, +0.021], 4e-9, 19/100 | +0.0173 [+0.012, +0.023], 3e-8, 12/75 |
| `supermat_fused_rm` | relit PSNR | −0.74 dB [−0.98, −0.50], 3e-8, 23/100 | −0.77 dB [−1.04, −0.49], 1e-6, 17/75 |
| `unbake_unguided` | BC MAE | +0.0046 [+0.003, +0.006], 3e-6, 30/100 | +0.0041 [+0.002, +0.006], 2e-4, 24/75 |
| `unbake_unguided` | relit PSNR | −0.18 dB [−0.31, −0.06], 0.01, 42/100 | −0.15 dB [−0.30, −0.00], 0.14, 35/75 |

On the new objects both questions stay confirmed by the pre-registered rule; the guidance's relighting gain alone is
not significant there (Holm p = 0.14).

### Secondary findings (uncorrected)

- **Every ablation step helps.** Base color MAE: unguided with fused roughness/metallic 0.139 → guided 0.126 → 3-seed
  ensemble 0.120 → de-lit 0.120 → blend 0.110. De-lighting mainly improves SSIM and LPIPS.
- **The blend with SuperMat** improves every metric over `unbake_no_blend` (base color MAE −0.010, p = 0.001; relit
  PSNR +0.48 dB, p = 4e-4).
- **Fused 16-view roughness** beats SuperMat's own (MAE 0.199 vs 0.226, p = 0.002); metallic is a tie (p = 0.42).

### Material Anything

Material Anything was run after the main run on the same 400 inputs and scored the same way. It failed on 8 inputs:
all 4 bakes of 2 objects (730e8ae49ecd, 93bf472ffcbe), on every attempt, including a separate retry with the same code
and settings. Both objects are completely flat (730e8ae49ecd is a single square of 2 triangles, 93bf472ffcbe is 928
triangles in one plane). Material Anything first renders the mesh from directions along the mesh's own principal axes;
for a flat mesh one of them is edge-on and sees no surface, and its renderer crashes on the empty depth map. All other
methods handled both objects. Material Anything is therefore scored on the remaining 98 objects, while the primary
tests and all other rows keep all 100.

On the 98 shared objects, paired against `unbake` (uncorrected), it is worse on every metric: base color MAE +0.065
(p = 4e-15), si3 +0.045, roughness MAE +0.063, metallic MAE +0.196 (p = 3e-10), relit PSNR −4.09 dB (p = 2e-17), SSIM
−0.160, LPIPS +0.028. It beats input as albedo on base color (MAE 0.173 vs 0.182, si3 0.105 vs 0.142) but falls below it
on roughness, metallic and every relit metric; metallic is its weakest map. On the new objects (74 for Material
Anything) the picture is the same.

### Data, deviations and compute

- **No failed prediction in the main run**: all 12 of its variants were scored on all 400 inputs.
- **6 objects replaced** (owner's decision): 4 had ground truth and bakes that do not share geometry or UV layout in the
  dataset version used (f5cfa7f78fb8, a skinned mesh with a dropped root transform; ccfd2154e5c1 and bee50f8bc0d9,
  different UV layout; a216d13d44ea, non-triangle primitives), and 2 were found corrupted (5278790459212e,
  f031ba1896e3). Their predictions were deleted. The 6 replacements, checked to have bakes matching their ground truth,
  ran in an extra batch with lights chosen so that every light is still used 50 times. One of the dropped objects had
  been used in earlier experiments, hence 75 rather than 74 new objects.
- **Material Anything was left out of the main run** by the owner and run afterwards, one batch at a time, with its
  scores merged into each batch's metrics. It was paused once by the owner and stopped by 6 pod restarts; each restart
  resumed without redoing a finished prediction. For about an hour it shared the GPU with another evaluation, which
  slowed those inputs but does not affect results.
- **Interim results were looked at** 4 times during the main run on the owner's request; nothing was changed.
- **Compute.** Main run: about 30 GPU hours of logged steps (guided sampling 15.4 h, unguided 6.2 h, SuperMat 2.1 h,
  SuperMat views 1.7 h, evaluation 2.8 h, the rest 1.7 h), plus 1.2 h archiving, 0.8 h smoke test and about 2 h of
  steps cut short by 6 pod restarts. Material Anything: about 46 GPU hours (6.9 min per prediction, plus setup and
  evaluation) and about 15 GB of VRAM.

## DTC

Running since 2026-12-31, with the same code, variants and protocol as Objaverse; Material Anything is not run.

- **Objects.** All 100 DTC objects of dataset version ea335d96; 30 were used in earlier experiments (and were seen
  when the 50/50 blend weight was chosen), so DTC is not a fully fresh test set. The 70 new objects are reported
  separately.
- **Batches.** 10 batches of 10 objects. Each batch downloads only the files it needs from the pinned dataset version,
  verified by hash, and deletes them again after its predictions are archived.
- **Interim results** are looked at after every batch on the owner's request; nothing is changed because of them.

Results, deviations and compute follow when all batches are done.

## Predictions

All predictions and per-batch metrics are archived in the private Hugging Face dataset `JonathanSickert/unbake-preds`,
every file verified by size and hash after upload. Objaverse: 47,953 files (18.44 GB) for the main run and 3,505 files
(2.25 GB) for Material Anything, plus a 1,019-file smoke test on 2 development objects. DTC: added batch by batch.

## Versions

- Code: commit f9b2f33 for the main runs, 9215849 for Material Anything, 555de1a for the Objaverse statistics; the
  DTC data handling (selection from the Hub, per-batch download) is in 17b4919 and c011c96.
- Dataset `JonathanSickert/unbake`. Objaverse: 3ef044ef1c6a0f9063cd2b7cb54a3daf2765b5cc (94 objects),
  6217c0cefd6f13a933ab2fe2fcccdcaddb978b67 (4 replacements) and ea335d9686f07cd57cb988d2241c108319116b37 (2 replacements);
  the 94 are byte-identical in all three. DTC: ea335d9686f07cd57cb988d2241c108319116b37.
