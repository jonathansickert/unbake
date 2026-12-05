# Experiments_Full: all methods on the UnBake dataset (complete)

## Setup

- **Inputs:** 240 of 240 dataset inputs (item × baked lighting), processed in a random order (seed 0, batches of 10): 30 objects, 8 environment maps. Every number below is over the same 240 inputs.
- **UV metrics:** surface-area-weighted MAE against the ground-truth PBR maps, in the input's UV layout.
- **Base color SI-MAE:** scale-invariant MAE. The predicted base color is rescaled to the ground truth by area-weighted least squares before scoring, with one scale (SI-MAE) or one scale per channel (RGB). The scale uses the ground truth, so these are oracle numbers: they measure the error that is not overall brightness / tint.
- **Relighting:** 3 held-out environment maps × 8 views; LPIPS on the full frame, PSNR / SSIM / MAE on object pixels, averaged per input over env maps and views.
- **Settings:** TRELLIS.2 at 1024³, seed 42. UnBake: rebake loss with visibility, 4× observations, smooth normals, SuperMat single-view prior on roughness / metallic (16 views), β = 1. Detail recovery: σ = 2, f_max = 2. Fused r/m: the 16-view SuperMat predictions fused per texel.

## Current method (UnBake, as run here)

**Task.** Input: a mesh with UVs and a baked texture (lighting baked in, exported unlit; exposure-normalized per bake). Output: base color, roughness and metallic textures in the input's own UV layout, so the asset can be relit.

**Pipeline per input** (details in the method document):

1. **Preprocessing.** The mesh is converted to TRELLIS.2's sparse voxel shape latent at 1024³. The conditioning image is an unlit render of the baked asset.
2. **Observations.** The baked texture is sampled onto the voxels (4× supersampled UV observations, linearized).
3. **Lighting model.** Lambertian shading under distant lighting in order-2 spherical harmonics, with a per-voxel transfer that includes visibility (shadow maps) and uses smooth normals.
4. **Guided sampling.** The TRELLIS.2 material stage (rectified flow, 12 Euler steps, same seed as the unguided baseline). At the 6 steps with t ≤ 0.8 the clean latent estimate is decoded by the frozen material decoder and corrected in 3 iterations with two losses:
   - **Rebake loss:** Huber loss between the re-shaded prediction c · (tᵀL) and the observations. The lighting L is refit by ridge least squares at every evaluation, so the loss is invariant to a global scale and a per-channel tint of the base color: brightness is left to the generative prior.
   - **2D prior loss** on roughness and metallic only: 16 unlit orthographic views → SuperMat's single-view network → per-voxel fusion (cos² view weighting, depth test), confidence weights w = 1 / (1 + (σ/τ)²). The base color is deliberately not in this loss.
   - The two gradients are RMS-normalized separately and combined with β = 1, step size η = 0.05. Sampling continues from the corrected estimate with the predicted noise.
5. **Output.** The final latent is decoded and sampled per texel (trilinear) into the input's UV layout.
6. **Post-processing (full pipeline, "UnBake + detail + fused r/m"):**
   - **Fused r/m:** roughness and metallic are replaced by the same 16-view SuperMat predictions, fused directly per texel instead of through the latent (texels no view sees take the nearest seen texel).
   - **Detail recovery:** the lighting is refit per texel with the predicted base color (robust least squares), D = o / (tᵀL), and only D's high frequencies are transferred: c = c_pred · clamp(D / blur_σ(D), 1/2, 2), σ = 2 texels, blur restricted to UV islands.

**Baselines.** Input as albedo (baked texture as base color, roughness 0.5, metallic 0); unguided TRELLIS.2 (1024³, seed 42); SuperMat (6 views with UV refinement); TRELLIS.2 base color + SuperMat r/m; SuperMat's base color with the same detail recovery and fused r/m.

**Cost in this run** (24 GB MIG slice): about 3.5 min per input for all methods and evaluation, of which guided sampling is about 2 min. 240 inputs took about 14 h of compute.

## Results

Mean over 240 inputs; best per column in bold. ↓ lower is better, ↑ higher is better.

| Method | Base color MAE ↓ | Base color SI-MAE ↓ | Base color SI-MAE (RGB) ↓ | Roughness MAE ↓ | Metallic MAE ↓ | Relit LPIPS ↓ | Relit PSNR ↑ | Relit SSIM ↑ | Relit MAE ↓ |
|---|---|---|---|---|---|---|---|---|---|
| Input as albedo | 0.197 | 0.157 | 0.150 | 0.243 | 0.317 | 0.052 | 16.48 | 0.787 | 0.128 |
| TRELLIS.2 | 0.140 | 0.099 | 0.088 | 0.359 | 0.333 | 0.069 | 14.97 | 0.646 | 0.152 |
| SuperMat | 0.130 | **0.080** | **0.074** | 0.201 | 0.285 | 0.055 | 18.07 | 0.773 | 0.110 |
| TRELLIS.2 bc + SuperMat r/m | 0.140 | 0.099 | 0.088 | 0.201 | 0.285 | 0.061 | 17.07 | 0.709 | 0.120 |
| SuperMat + detail | 0.131 | **0.080** | **0.074** | 0.201 | 0.285 | 0.047 | 18.10 | 0.797 | 0.109 |
| SuperMat + detail + fused r/m | 0.131 | **0.080** | **0.074** | **0.191** | **0.267** | **0.046** | **18.24** | **0.802** | **0.108** |
| UnBake | **0.128** | 0.088 | 0.078 | 0.257 | 0.278 | 0.059 | 17.42 | 0.751 | 0.116 |
| UnBake + detail | 0.132 | 0.091 | 0.082 | 0.257 | 0.278 | 0.053 | 17.42 | 0.774 | 0.116 |
| UnBake + fused r/m | **0.128** | 0.088 | 0.078 | **0.191** | **0.267** | 0.056 | 18.02 | 0.764 | 0.109 |
| UnBake + detail + fused r/m | 0.132 | 0.091 | 0.082 | **0.191** | **0.267** | 0.050 | 18.04 | 0.789 | **0.108** |

## Findings

1. **Base color.** UnBake has the lowest mean base color MAE (0.128; SuperMat 0.130, unguided TRELLIS.2 0.140, input 0.197), but its lead over SuperMat is not significant (UnBake − SuperMat -0.0021 [-0.0104, +0.0062]; UnBake better on 42% of the inputs). After an oracle brightness rescaling SuperMat is significantly better (0.080 vs. 0.088; +0.0077 [+0.0032, +0.0122]): SuperMat removes the baked shading better. UnBake's overall brightness is not closer on a typical input (median |log scale| 0.21 vs. 0.18), but it makes fewer large brightness errors (90th percentile 0.53 vs. 0.56), which lowers its mean raw MAE although it is better on fewer than half of the inputs. Every method's base color is too dark on most inputs (median fitted scale > 1: UnBake 1.14, SuperMat 1.07).
2. **Guidance** improves on unguided TRELLIS.2 in every UV metric (base color 0.140 → 0.128, roughness 0.359 → 0.257, metallic 0.333 → 0.278) and in relit PSNR (14.97 → 17.42 dB).
3. **Roughness / metallic.** The 16-view SuperMat estimates fused directly into the UV layout are the best roughness (0.191) and metallic (0.267), and the only roughness clearly below the constant 0.5 (0.243); metallic gains less over the constant 0 (0.317). With the guided base color they add +0.60 dB relit PSNR over the guided r/m.
4. **Detail recovery** trades base color accuracy (UnBake 0.128 → 0.132) for relit appearance (SSIM 0.751 → 0.774, LPIPS 0.059 → 0.053).
5. **Relighting, full pipelines.** With detail recovery and fused r/m on both, relit PSNR is tied (18.24 dB SuperMat vs. 18.04 dB UnBake base color), LPIPS is significantly better with the SuperMat base color (0.046 vs. 0.050) and SSIM is significantly better with the SuperMat base color (0.802 vs. 0.789); relit MAE is tied. So the guided base color does not improve relighting over SuperMat's. The scale-invariant base color error, where SuperMat leads, matches the relighting ranking; the raw MAE does not. A relighting gain from guidance needs better shading removal in the base color, not a better overall brightness.

## Analysis

### A1. Significance at the object level

The 8 lightings of one object are not independent, so the per-input confidence intervals in *Paired comparisons* are too narrow. Below are the same differences averaged per object first (n = 30 objects, 95% bootstrap CI, Wilcoxon signed-rank p):

| Comparison | Metric | Mean difference | 95% CI | p | Objects better |
|---|---|---|---|---|---|
| UnBake − TRELLIS.2 | Base color SI-MAE ↓ | −0.0114 | [−0.0162, −0.0070] | < 0.001 | 22/30 |
| UnBake − TRELLIS.2 | Roughness MAE ↓ | −0.1012 | [−0.1489, −0.0531] | 0.001 | 26/30 |
| UnBake − TRELLIS.2 | Relit PSNR ↑ | +2.46 | [+1.66, +3.27] | < 0.001 | 25/30 |
| UnBake − SuperMat | Base color MAE ↓ | −0.0021 | [−0.0239, +0.0171] | 0.47 | 12/30 |
| UnBake − SuperMat | Base color SI-MAE ↓ | +0.0077 | [−0.0029, +0.0177] | 0.10 | 11/30 |
| UnBake + fused r/m − UnBake | Relit PSNR ↑ | +0.60 | [+0.25, +0.99] | 0.007 | 22/30 |
| Full pipelines (UnBake − SuperMat base color) | Base color SI-MAE ↓ | +0.0115 | [+0.0023, +0.0210] | 0.008 | 7/30 |
| Full pipelines (UnBake − SuperMat base color) | Relit PSNR ↑ | −0.20 | [−0.75, +0.42] | 0.37 | 13/30 |
| Full pipelines (UnBake − SuperMat base color) | Relit LPIPS ↓ | +0.0045 | [+0.0003, +0.0089] | 0.16 | 12/30 |
| Full pipelines (UnBake − SuperMat base color) | Relit SSIM ↑ | −0.013 | [−0.030, +0.005] | 0.055 | 10/30 |

- **Robust at the object level:** guidance vs. unguided TRELLIS.2 (every metric), fused vs. guided r/m, and SuperMat's lower SI-MAE once detail recovery is applied to both.
- **Not established at the object level:** UnBake vs. SuperMat base color without post-processing (SI-MAE p = 0.10, UnBake better on 11 of 30 objects), and the full-pipeline relighting differences (LPIPS, SSIM). These are trends, not significant results. Finding 5 should be read with this in mind.

### A2. Where guidance helps: shading strength and lighting

Inputs split into thirds by how much shading the input carries (input-as-albedo SI-MAE):

| Shading | n | Input | TRELLIS.2 | UnBake | SuperMat | UnBake − TRELLIS.2 | UnBake − SuperMat |
|---|---|---|---|---|---|---|---|
| weak | 80 | 0.072 | 0.082 | 0.068 | 0.059 | −0.014 | +0.009 |
| medium | 80 | 0.137 | 0.098 | 0.085 | 0.074 | −0.013 | +0.011 |
| strong | 80 | 0.263 | 0.117 | 0.110 | 0.106 | −0.007 | +0.004 |

(base color SI-MAE). On weakly shaded inputs unguided TRELLIS.2 is *worse* than the input itself (0.082 vs. 0.072), and guidance brings it back below. Guidance's gain halves under strong shading, where all methods converge (0.106–0.117).

Per baking environment map (30 inputs each):

| Env map | Input SI-MAE | UnBake − TRELLIS.2 | UnBake − SuperMat | Full pipelines, relit PSNR UnBake − SuperMat |
|---|---|---|---|---|
| citrus_orchard_puresky | 0.107 | −0.020 | −0.000 | +0.58 dB |
| pergola_walkway | 0.110 | −0.016 | +0.000 | −0.08 dB |
| monkstown_castle | 0.116 | −0.015 | −0.000 | +0.22 dB |
| sundowner_deck | 0.145 | −0.013 | −0.002 | +0.21 dB |
| golden_bay | 0.164 | −0.011 | +0.011 | −0.56 dB |
| newman_lobby | 0.194 | −0.011 | +0.019 | −0.27 dB |
| victoria_sunset | 0.197 | −0.007 | +0.021 | −0.95 dB |
| river_alcove | 0.226 | +0.002 | +0.013 | −0.73 dB |

Under the four softer, sky-dominated lightings UnBake ties SuperMat's base color and gives the better or equal full-pipeline relighting. SuperMat's whole lead comes from the four harsher lightings: low sun (sunset, golden bay), an indoor lobby and an alcove. Under river_alcove guidance doesn't help at all. Hypothesis, not yet tested: these are the lightings the order-2 SH Lambertian model with clipped 8-bit targets represents worst (hard shadows, strong colored light, interreflections and local emitters). So the rebake loss has a wrong target there.

### A3. Metal vs. non-metal objects

Objects grouped by ground-truth mean metallic (= the metallic MAE of the constant 0):

| Objects | n | Metallic: constant 0 | TRELLIS.2 | UnBake | fused r/m | Base color SI-MAE: UnBake / SuperMat | Relit PSNR (full pipelines): UnBake / SuperMat |
|---|---|---|---|---|---|---|---|
| metal (> 0.5) | 9 | 0.713 | **0.385** | 0.455 | 0.464 | **0.084** / 0.099 | **17.12** / 16.79 |
| mixed | 11 | 0.248 | 0.299 | 0.245 | **0.235** | 0.092 / **0.077** | 17.06 / **17.33** |
| non-metal (≤ 0.1) | 10 | **0.034** | 0.325 | 0.157 | 0.124 | 0.086 / **0.066** | 19.95 / **20.55** |

- **The base color pattern flips:** on metal objects UnBake's base color and relighting beat SuperMat's; on non-metal objects SuperMat's are clearly better. The overall averages hide two opposite effects.
- **Metallic:** the SuperMat prior underestimates metal. On metal objects guidance pulls TRELLIS.2's metallic in the wrong direction (0.385 → 0.455), and the fused maps are no better. On non-metal objects the prior is what removes TRELLIS.2's spurious metal (0.325 → 0.157 → 0.124), although the constant 0 is still far better (0.034). No method gets metallic right on both groups.
- Only 9–11 objects per group, so treat this as a strong pattern rather than a measurement.

### A4. Consistency across lightings

A de-lighting method should give the same albedo whatever the baking light. Standard deviation over an object's 8 lightings, averaged over objects:

| Method | Base color MAE | Base color SI-MAE | log brightness scale |
|---|---|---|---|
| Input as albedo | 0.050 | 0.044 | 0.145 |
| TRELLIS.2 | 0.035 | 0.025 | 0.109 |
| SuperMat | **0.030** | **0.016** | 0.107 |
| UnBake | 0.035 | 0.025 | **0.103** |

Guidance lowers the mean error but does not make the base color more consistent across lightings: its spread equals unguided TRELLIS.2's. SuperMat's structure is about 35% more consistent. All methods' brightness depends on the lighting about equally.

### A5. Brightness

| Method | MAE removed by 1 scale / per-channel scale | Median fitted scale | Too dark (scale > 1) | median / 90th pct. abs(log scale) |
|---|---|---|---|---|
| Input as albedo | 20% / 24% | 1.24 | 75% | 0.29 / 0.68 |
| TRELLIS.2 | 29% / 37% | 1.18 | 75% | 0.22 / 0.55 |
| SuperMat | 38% / 43% | 1.07 | 57% | 0.18 / 0.56 |
| UnBake | 31% / 39% | 1.14 | 70% | 0.21 / 0.53 |

About 40% of every method's base color error is overall brightness and tint. The bakes are exposure-normalized, so absolute brightness is not observable from the input. The rebake loss is scale-invariant by construction, so UnBake's brightness comes from the generative prior and stays close to TRELLIS.2's (both too dark on about 3 in 4 inputs). Better brightness has to come from a prior on typical albedo, not from the rebake loss.

### A6. UnBake and SuperMat are complementary

Per input, the two base colors' SI-MAE correlate only moderately (r = 0.58). The two full pipelines' relit PSNR differs by 1.85 dB on average, and UnBake's base color wins on 41% of inputs. Choosing the better one per input with an oracle would give 19.06 dB, vs. 18.24 dB (SuperMat) and 18.04 dB (UnBake). That oracle gap (+0.8 dB), together with A2 and A3, says the two err on different inputs. A non-oracle selection or fusion is worth more than further tuning of either alone.

## Paired comparisons

Per-input differences over the 240 inputs, with a 95% confidence interval of the mean (normal approximation). An interval that excludes 0 is a significant difference.

**Guidance: UnBake vs. unguided TRELLIS.2** (UnBake − TRELLIS.2; negative is better for ↓ metrics)

| Metric | Mean difference | 95% CI | Inputs where UnBake is better |
|---|---|---|---|
| Base color MAE ↓ | -0.0121 | [-0.0145, -0.0096] | 74% |
| Base color SI-MAE ↓ | -0.0114 | [-0.0139, -0.0089] | 70% |
| Roughness MAE ↓ | -0.1012 | [-0.1208, -0.0816] | 85% |
| Metallic MAE ↓ | -0.0550 | [-0.0803, -0.0297] | 50% |
| Relit PSNR ↑ | +2.455 | [+2.116, +2.794] | 83% |

**Base color: UnBake vs. SuperMat** (UnBake − SuperMat; negative is better for ↓ metrics)

| Metric | Mean difference | 95% CI | Inputs where UnBake is better |
|---|---|---|---|
| Base color MAE ↓ | -0.0021 | [-0.0104, +0.0062] | 42% |
| Base color SI-MAE ↓ | +0.0077 | [+0.0032, +0.0122] | 40% |
| Base color SI-MAE (RGB) ↓ | +0.0034 | [-0.0012, +0.0079] | 45% |

**Detail recovery on UnBake** (UnBake + detail − UnBake; negative is better for ↓ metrics)

| Metric | Mean difference | 95% CI | Inputs where UnBake + detail is better |
|---|---|---|---|
| Base color MAE ↓ | +0.0044 | [+0.0031, +0.0057] | 34% |
| Base color SI-MAE ↓ | +0.0036 | [+0.0024, +0.0049] | 38% |
| Relit LPIPS ↓ | -0.0058 | [-0.0070, -0.0046] | 77% |
| Relit SSIM ↑ | +0.0236 | [+0.0200, +0.0273] | 84% |

**Fused r/m vs. guided r/m (UnBake base color)** (UnBake + fused r/m − UnBake; negative is better for ↓ metrics)

| Metric | Mean difference | 95% CI | Inputs where UnBake + fused r/m is better |
|---|---|---|---|
| Roughness MAE ↓ | -0.0666 | [-0.0852, -0.0481] | 72% |
| Metallic MAE ↓ | -0.0114 | [-0.0278, +0.0050] | 49% |
| Relit PSNR ↑ | +0.601 | [+0.420, +0.782] | 65% |
| Relit LPIPS ↓ | -0.0029 | [-0.0038, -0.0019] | 68% |

**Fused r/m vs. constants (0.5 / 0)** (UnBake + fused r/m − Input as albedo; negative is better for ↓ metrics)

| Metric | Mean difference | 95% CI | Inputs where UnBake + fused r/m is better |
|---|---|---|---|
| Roughness MAE ↓ | -0.0523 | [-0.0630, -0.0415] | 71% |
| Metallic MAE ↓ | -0.0497 | [-0.0736, -0.0259] | 56% |

**Full pipelines: UnBake vs. SuperMat base color (both + detail + fused r/m)** (UnBake + detail + fused r/m − SuperMat + detail + fused r/m; negative is better for ↓ metrics)

| Metric | Mean difference | 95% CI | Inputs where UnBake + detail + fused r/m is better |
|---|---|---|---|
| Base color MAE ↓ | +0.0010 | [-0.0073, +0.0093] | 36% |
| Base color SI-MAE ↓ | +0.0115 | [+0.0075, +0.0156] | 32% |
| Relit LPIPS ↓ | +0.0045 | [+0.0026, +0.0065] | 42% |
| Relit PSNR ↑ | -0.197 | [-0.491, +0.097] | 41% |
| Relit SSIM ↑ | -0.0133 | [-0.0206, -0.0059] | 34% |
| Relit MAE ↓ | +0.0005 | [-0.0045, +0.0055] | 44% |

---

## Suggested next steps

These follow from the sections *Findings* and *Analysis* (A1–A6) above and are ordered by expected gain per GPU hour.
Cost estimates come from this run: guided sampling takes about 2 min per input, so 8 h for all 240 inputs. The full
pipeline with evaluation takes about 3.5 min per input, so 14 h. Pods restart every ~6 h, so every run has to be
resumable (the interleaved run driver is). A random 60-input subset (6 batches, ~2 h guided) is enough to see
effects of the size discussed here. Check results at the object level (A1), not only per input.

### 1. Choose or fuse UnBake and SuperMat base color per input (no new sampling)

**Why:** the two base colors err on different inputs (A6). An oracle per-input choice gives 19.06 dB relit PSNR,
vs. 18.24 / 18.04 dB. UnBake wins on metal objects and soft lighting; SuperMat wins on non-metal objects and harsh
lighting (A2, A3).

**What:**
- Look for a criterion that needs no ground truth: the rebake residual of each candidate (refit lighting, Huber
  error against the input), the 2D prior's confidence, or the fused metallic as a metal indicator.
- First check how well each criterion predicts the per-input winner on the existing predictions. Then try a
  per-texel blend weighted by the local rebake residual.

**Cost:** CPU/GPU minutes per input, on existing predictions. **Expected:** part of the +0.8 dB oracle gap.

### 2. A scale-invariant base color term from SuperMat in the guidance

**Why:** SuperMat removes shading better on non-metal objects and under harsh light (A2, A3), and its structure is
more consistent across lightings (A4). The base color was left out of the 2D prior loss because the 2D models'
albedo is too bright and fought the rebake loss.

**What:** add SuperMat's base color to the prior loss in a form that ignores brightness and tint. For example, fit a
per-channel scale to the decoded base color before the L1, or compare log-chromaticity and local gradients. The
rebake loss stays as it is, and brightness stays with the generative prior. Sweep the weight of the new term on the
60-input subset.

**Cost:** about 2 h per setting on the subset. **Expected:** SI-MAE closer to SuperMat's (0.080), while keeping
guidance's advantage on metal objects.

### 3. Fix metallic

**Why:** no method gets metallic right on both object groups (A3):
- The SuperMat prior underestimates metal, and guidance makes metal objects worse (0.385 → 0.455).
- On non-metal objects every method is far worse than the constant 0 (0.124 or more vs. 0.034).

**What (cheap post-processing first):**
- binarize metallic (on the first 10 assets, 76% of ground-truth texels were near 0 or 1; check on this dataset);
- an object-level metal / non-metal decision from the fused prior plus TRELLIS.2's unguided metallic;
- lower the metallic weight λ_m in the guidance, or gate it by the prior's confidence.

**Cost:** minutes on existing predictions for the post-processing; about 2 h on the subset for λ_m.
**Expected:** metallic MAE well below the current 0.267.

### 4. A better shading model where the rebake target is wrong

**Why:** guidance stops helping under harsh lighting (river_alcove +0.002, victoria_sunset −0.007; A2). The likely
cause is the order-2 SH Lambertian model on clipped 8-bit targets: hard shadows, strong colored light,
interreflections. This is a hypothesis.

**What:**
- **Test first:** correlate the per-input rebake residual of the ground-truth albedo with the guidance gain. If the
  model can't even explain the ground truth, the target is wrong.
- **Fixes:** use the HDR radiance bakes that every input has as
  unclipped rebake targets, and/or a higher SH order or a per-region lighting.

**Cost:** the test takes minutes. The fix is about 1 day of implementation plus 2 h on the subset.

### 5. Seed ensemble + de-lighting (Henrik's pipeline) on the current dataset

**Why:** on the first dataset (80 inputs), this pipeline reached base color SI-MAE 0.058, vs. 0.071 unguided
(Henrik's ensemble / de-lighting results). It has never been run on the current 30-object dataset.

**What:**
- Merge Henrik's branch: it touches the guided sampling code, so conflicts with the uncommitted
  changes are expected.
- Add two methods to the interleaved driver:
  - seeds 42 / 1 / 2 + seed ensemble;
  - + de-lighting.
- De-lighting can also be applied to SuperMat's base color (cheap).

**Cost:** 2 extra guided seeds, so about 4 h on the subset or 16 h on everything. De-lighting takes seconds per input.

### 6. Ablations needed for the write-up

- **β = 0 (rebake only):** separates the rebake loss's effect on base color from the prior's. Guided only, 8 h for
  all inputs (or 2 h on the subset).
- **Rebake without visibility**, and **guidance window / iterations:** only if time allows. These are settled on the
  cauldron, not on the dataset.

### 7. Evaluation and housekeeping

- Report object-level CIs (A1) in the generated summary, instead of only the per-input normal
  approximation, which overstates significance.
- Add scale-aligned relighting metrics, so relighting isn't dominated by brightness either (A5).
- Commit the current code: run driver, summary generator, memory/quota fixes, slide figure script. Then merge
  Henrik's branch.

**Suggested order:** 1 and 3 (no new sampling, results in a day), then the test in 4, then 2 on the subset, then 5
and 6 as one longer run.
