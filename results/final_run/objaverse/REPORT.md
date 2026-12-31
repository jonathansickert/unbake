# UnBake final run: Objaverse (100 evaluation objects, 400 inputs)

**Does UnBake add anything to SuperMat? Confirmed.** `unbake` beats `supermat_fused_rm` (the same roughness/metallic,
SuperMat's base color) on base color MAE by 0.016 and on relit PSNR by 0.74 dB (Holm p = 4e-9 and 3e-8, n = 100
objects). **Does the guidance matter? Confirmed.** `unbake` beats `unbake_unguided` on base color MAE by 0.0046
(Holm p = 3e-6) and on relit PSNR by 0.18 dB (Holm p = 0.01). The 75 new objects point the same way (details below).
DTC was not run. Material Anything, a secondary baseline outside these tests, is far behind `unbake` on every metric
(relit PSNR −4.09 dB, base color MAE +0.065, p < 1e-14, uncorrected, on the 98 objects it has; it failed on 2).

## Results (object = unit, its 4 bakes averaged first; full tables in STATS.md)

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

† Material Anything failed on all 4 bakes of 2 objects (730e8ae49ecd, 93bf472ffcbe); its row is over the other 98
objects (392 inputs), every other row over all 100. On the same 98 objects it is worse than `unbake` on every metric
(paired, uncorrected): base color MAE +0.065 (p = 4e-15), si3 +0.045, roughness +0.063, metallic +0.196 (p = 3e-10),
relit PSNR −4.09 dB (p = 2e-17), SSIM −0.160, LPIPS +0.028. It beats input as albedo on base color (MAE 0.173 vs
0.182, si3 0.105 vs 0.142) but is below it on roughness, metallic and every relit metric; metallic is its weakest map. On the 75 new objects (74 for Material Anything) the picture is the same.

Primary tests (Wilcoxon, Holm over these 4; difference = method − `unbake`; positive MAE / negative PSNR: `unbake` better):

| Comparison | Metric | All objects (n = 100): diff [95% CI], Holm p, method better | New objects only (n = 75) |
|---|---|---|---|
| `supermat_fused_rm` | BC MAE | +0.0162 [+0.011, +0.021], 4e-9, 19/100 | +0.0173 [+0.012, +0.023], 3e-8, 12/75 |
| `supermat_fused_rm` | relit PSNR | −0.74 dB [−0.98, −0.50], 3e-8, 23/100 | −0.77 dB [−1.04, −0.49], 1e-6, 17/75 |
| `unbake_unguided` | BC MAE | +0.0046 [+0.003, +0.006], 3e-6, 30/100 | +0.0041 [+0.002, +0.006], 2e-4, 24/75 |
| `unbake_unguided` | relit PSNR | −0.18 dB [−0.31, −0.06], 0.01, 42/100 | −0.15 dB [−0.30, −0.00], 0.14, 35/75 |

On the new objects both questions stay confirmed by the primer's rule (both means favor `unbake`, at least one corrected
p < 0.05); the guidance's relighting gain alone is not significant there (Holm p = 0.14). Secondary (uncorrected, see
STATS.md): every ablation step helps (base color MAE: unguided + fused r/m 0.139 → guided 0.126 → 3-seed ensemble
0.120 → de-lit 0.120 → blend 0.110; de-lighting mainly improves SSIM/LPIPS); the blend improves every metric over
`unbake_no_blend` (MAE −0.010, p = 0.001; PSNR +0.48 dB, p = 4e-4); the fused 16-view roughness beats SuperMat's own
(0.199 vs 0.226, p = 0.002), metallic is a tie (p = 0.42).

## Failed or dropped inputs, deviations, compute

- **The main run had no failed prediction**: its 12 variants were scored on all 400 inputs. **Material Anything
  failed on 8 inputs**, all 4 bakes of 2 objects in b09, on every attempt (retried once per run, 3 runs). Both crash
  in Material Anything's own renderer (`get_relative_depth_map`, `lib/render_helper.py`): one of its camera views sees
  no part of the mesh, so the depth map is empty. Confirmed on 2026-12-31 by a separate retry of one bake each
  (730e8ae49ecd citrus_orchard_puresky_2k_rot163, 93bf472ffcbe monkstown_castle_2k_rot095; same code and settings,
  same error after 79 s each; `retry_ma_failures.sh`, logs in `~/.cache/unbake_final/ma_retry_2026-12-31/`). Both are listed in `failed_ma_b09.txt` and in `receipts/b09_material_anything.json`; the statistics
  score Material Anything on the 98 objects it has (`stats --partial material_anything`, commit 555de1a).
- **6 objects replaced** (owner's decision; the plan was edited, originals in `dropped/`): 4 had ground truth and bakes
  that do not share geometry/UV in dataset commit 3ef044ef (f5cfa7f78fb8 skinned mesh with a dropped root transform;
  ccfd2154e5c1, bee50f8bc0d9 different UV layout; a216d13d44ea non-triangle primitives), 2 were found corrupted by the
  owner (5278790459212e, f031ba1896e3). Their predictions were deleted. 6 replacements (dataset commits 6217c0ce and
  ea335d96, checked: bakes match ground truth) ran in an extra batch b10 with lights chosen so that every light is
  again used 50 times. Hence 75 (not 74) new objects: f031ba1896e3 was one of the 26 earlier-used ones.
- **Material Anything** left out of the main run by the owner (`--skip material_anything`, commit f9b2f33). It ran
  afterwards on all 400 inputs, 2026-12-26 to 2026-12-31, with commit 9215849 (adds `archive --only`), one batch at a
  time; each batch's scores were merged into its metrics (pre-merge copies in `metrics_before/`). Paused once by the
  owner and stopped by 6 pod restarts; every restart resumed without redoing a finished prediction. From 2026-12-28
  21:36 to 22:32 it shared the GPU with another evaluation, which slowed those inputs (no effect on results).
  `STATS.md` before Material Anything was added: `STATS_without_ma.md`; this report before: `REPORT_without_ma.md`.
- **Interim results were looked at** 4 times on the owner's request (after b00, b01, b03, b05); nothing was changed.
- Roughness/metallic outputs carry no `meta.json` (only `textured.glb`); not needed by any check.
- Uploads used the write token `HF_PREDS_WRITE`; the default token had no write access.
- **Compute**: about 30 GPU hours in logged steps (guided sampling 15.4 h, unguided 6.2 h, SuperMat 2.1 h,
  SuperMat views 1.7 h, evaluation 2.8 h, the rest 1.7 h), plus 1.2 h archiving, 0.8 h smoke test and an estimated
  ~2 h of steps cut short by 6 pod restarts (every restart resumed without changing a finished prediction).
  Material Anything: about 46 GPU hours (44.8 h for its 392 predictions, about 6.9 min each; 1.1 h setup and
  evaluation), plus inputs cut short by restarts and its failed attempts. It needs about 15 GB of VRAM.

## Upload

`JonathanSickert/unbake-preds` (private): 11 batches, 47,953 files, 18.44 GB in `objaverse/predictions/<variant>/`,
metrics in `objaverse/metrics/bNN/`. Every batch has a receipt with `"wiped": true` (`receipts/b00.json` … `b10.json`),
each file verified by size and hash. Smoke test: 1,019 files, 0.36 GB, `smoke/`. Material Anything: 3,505 files,
2.25 GB in `objaverse/predictions/material_anything/`, with its scores merged into `objaverse/metrics/bNN/`; one
receipt per batch (`receipts/bNN_material_anything.json`), all 11 verified and wiped.

## Versions and files

Code: commit f9b2f33 (worktree `~/.cache/unbake_final/code`), Material Anything part 9215849 (`code_ma`),
`STATS.md` from 555de1a (`stats --set objaverse --old --partial material_anything`).
Dataset `JonathanSickert/unbake`: 3ef044ef1c6a0f9063cd2b7cb54a3daf2765b5cc (94 objects), 6217c0cefd6f13a933ab2fe2fcccdcaddb978b67
(4 replacements) and ea335d9686f07cd57cb988d2241c108319116b37 (2 replacements); the 94 are byte-identical in all three.
In `~/.cache/unbake_final/objaverse/`: `plan.json`, `STATS.md`, this report, `metrics/bNN/`, `receipts/`, `dropped/`;
every command with its timing in `~/.cache/unbake_final/commands.log`.
