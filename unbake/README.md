# UnBake: PBR materials for meshes with baked-in lighting

Install the repo once, editable, into the environment that has the TRELLIS.2 dependencies:

```sh
pip install --no-deps --no-build-isolation -e .     # unbake + trellis2, from the repo root
```

One asset, from the command line or from Python:

```sh
python main.py --input examples/cauldron_baked.glb --output output/cauldron --sm-dir ../SuperMat --ckpt-dir /tmp/supermat
```

```python
import unbake
unbake.run("examples/cauldron_baked.glb", "output/cauldron", sm_dir="../SuperMat", ckpt_dir="/tmp/supermat")
```

Default paths (`data/`, `output/`, `env_maps/`) point into the repository (`unbake/paths.py`). The library is in
`unbake/`; everything that runs is in `main.py` (one asset) and `scripts/` (datasets, evaluation, figures):

```
main.py                   UnBake on one asset (unbake.run)
unbake/                   the library: per-asset functions, no command lines; the public API is importable
                          from the package itself (from unbake import run, ensemble, blend, Glb, ...)
  dataset.py              dataset access: items, their lighting conditions, baked assets, ground truth
  predictions.py          prediction layout and the display names of the baselines
  paths.py                default locations (data/, output/, env_maps/)
  gltf.py                 GLB reading / writing that keeps the input's structure (Glb)
  materials.py            material maps of a GLB, material correspondence between two GLBs
  uv.py                   TRELLIS.2 space (TrellisFrame), UV rasterization, voxel materials -> UV layout
  views.py                orthographic views of the baked texture (SuperMat views, visibility, fusion)
  render.py               TRELLIS.2 PBR renderer: relighting, the unlit conditioning render, material channels
  pipeline/               UnBake, one module per step
    run.py                all steps on one asset (unbake.run)
    rebake.py             the rebake model: base color x SH shading with visibility, and its loss
    sampling.py           TRELLIS.2 material samples with rebake guidance
    ensemble.py           mean of the seeds
    delight.py            texture-resolution base color: baked color / fitted shading
    supermat_views.py     SuperMat single-view roughness / metallic on 16 views, and their fusion
    roughness_metallic.py the 16 views fused into a prediction's UV layout
    blend.py              base color blend of two predictions (UnBake: 50/50 with SuperMat)
  baselines/              SuperMat and Material Anything; both write the prediction layout
    common.py             textured.glb writer and texture helpers
    patches/              patch for the Material Anything repo
  evaluation/
    metrics.py            UV-space material metrics, image metrics
    summary.py            shared by the evaluation scripts: arguments, summaries, printed tables
    diagnostics.py        scale-invariant base color MAE, per-object paired tests
scripts/                  everything that runs on a whole dataset
  pipeline.py             the pipeline steps: sample, ensemble, delight, supermat-views, roughness-metallic, blend
  baselines.py            supermat, material-anything
  evaluate.py             uv, relit, diagnostics
  final_run.py            bookkeeping of the final run: plan, upload, verify, wipe, statistics
  download_dataset.py     fetch the dataset from Hugging Face
  figures/                figures and tables of the paper (figure_utils.py: methods, prediction sets, helpers)
```

## The method

UnBake runs the TRELLIS.2 material stage conditioned on the mesh and an unlit render of its baked texture, and
guides the sampler with a rebake loss: the decoded base color times Lambertian shading under order-2 SH lighting
(fitted at every step, with visibility from shadow maps of the mesh) must reproduce the baked texture
(`unbake/pipeline/rebake.py`, `sampling.py`). Three seeds are averaged (`ensemble`), the base color is recovered at
texture resolution by dividing the baked color by the fitted shading (`delight`), roughness and metallic come from
SuperMat's single-view network on 16 views fused into the UV layout (`supermat_views`, `roughness_metallic`), and the
base color is blended 50/50 in linear color with SuperMat's (`blend`). The same on a whole dataset:

```sh
D=data/objaverse; P=output/predictions; SM="--sm-dir ../SuperMat --ckpt-dir /tmp/supermat"
for s in 42 1 2; do python scripts/pipeline.py sample --data $D --seed $s --output $P/guided_s$s; done
python scripts/pipeline.py ensemble --members $P/guided_s42 $P/guided_s1 $P/guided_s2 --output $P/guided_ensemble
python scripts/pipeline.py delight --prior $P/guided_ensemble --output $P/guided_ensemble_delit
python scripts/pipeline.py supermat-views --data $D --output $P/supermat_views $SM
python scripts/pipeline.py roughness-metallic --data $D --predictions $P --prior-run $P/supermat_views \
    --variants unbake_no_blend=guided_ensemble_delit
python scripts/baselines.py supermat --input $D --out $P/supermat $SM
python scripts/pipeline.py blend --a $P/unbake_no_blend --b $P/supermat --w 0.5 --output $P/unbake
```

The full run with all ablations, baselines and the evaluation is in `experiments/final_run_primer.txt`.

## Prediction layout

Every method writes one folder per dataset input (an item's asset baked under one lighting), with the input's
geometry and UV layout, so both evaluations score any method the same way:

```
output/predictions/<method>/<item id>__<lighting name>/textured.glb   (+ cond.png, meta.json, ...)
```

`predictions.py` gives the baselines' folders display names (`METHOD_NAMES`); other folders are evaluated under their
folder name (UnBake: `unbake`). The input-as-albedo reference (baked texture as base color, roughness 0.5, metallic 0) is always
included.

## Baselines

| Module | Method |
|---|---|
| `scripts/pipeline.py sample --no-guide` | TRELLIS.2 material stage without guidance (same conditioning and seed): `trellis_unguided_1024`. |
| `scripts/baselines.py supermat` | SuperMat: 6 orthographic renders of the baked asset, multi-view prediction, back-projection into the UV layout and SuperMat's UV refinement. |
| `scripts/baselines.py material-anything` | Material Anything in its mode for textured meshes (36 views, UV refinement); needs `patches/material_anything_skip_controlnet.patch` in the MA repo. |

## Evaluation

| Module | Purpose |
|---|---|
| `scripts/evaluate.py uv` | Material accuracy in UV space: surface-area-weighted MAE / PSNR of base color, roughness and metallic against `pbr.glb`. Predictions are matched to the ground truth face by face (mesh names, order and material numbering may differ; a different UV layout is an error). |
| `scripts/evaluate.py relit` | Relighting: prediction and ground truth rendered under the held-out env maps in `env_maps/eval/` (not used to create the dataset, scaled to the same mean luminance), 8 held-out views; LPIPS on the full frame, PSNR / SSIM / MAE on object pixels. |
| `scripts/evaluate.py diagnostics` | Scale-invariant base color MAE, and per-object differences to a reference method with bootstrap intervals and Wilcoxon p-values. |

Both evaluations write one record per (item, lighting, method) and a summary to `metrics_uv.json` /
`metrics_relit.json`; missing predictions are skipped and reported. The renderer's SSAO samples are seeded per
view, so relit renders and metrics are reproducible. Normal maps are not used (smooth vertex normals for every
method).

## Figures

The figure scripts read one or more prediction sets (`--set objaverse=data/objaverse,output/predictions`) and show
the input, the baselines, UnBake and the ground truth; see `scripts/figures/figure_utils.py`. Rendered tiles are cached, so the
layout can be redone without a GPU. `scripts/figures/tables.py` writes the markdown and LaTeX tables from the metric files.

## Environment

- `transformers` 4.x (tested 4.57.1). 5.x renamed DINOv3's layers.
- `opencv-python-headless` 4.x (tested 4.11.0.86).
- xformers 0.0.31 on Blackwell (sm_120) dispatches to its Hopper-only FlashAttention-3 kernel;
  `unbake/pipeline/sampling.py` turns it off.
- Build the CUDA extensions for your GPU: set `TORCH_CUDA_ARCH_LIST` to its compute capability
  (`nvidia-smi --query-gpu=compute_cap --format=csv`).
- Gated weights: `facebook/dinov3-vitl16-pretrain-lvd1689m` and `briaai/RMBG-2.0`. Weights are cached in
  `HF_HOME` (default `/tmp/hf_cache`).

## Speed

Unguided sampling per input after the first one (the first run after a GPU change spends about a minute on Triton
autotuning); guided sampling takes about 1 min per input at 1024 on the full GPU, 2-3 min on a 24 GB slice.

| GPU | 1024 |
|---|---|
| A30 24 GB | ~55 s, 8.2 GB |
| RTX PRO 6000 Blackwell (MIG 1g.24gb) | ~50–60 s, 6.9 GB |
| RTX A5000 24 GB (stage-wise over the dataset) | ~18 s |
