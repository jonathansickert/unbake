# UnBake: PBR materials for meshes with baked-in lighting

Install the repo once, editable, into the environment that has the TRELLIS.2 dependencies:

```sh
pip install --no-deps --no-build-isolation -e .     # unbake + trellis2, from the repo root
```

Then every script runs as a module from the repo root (`python -m unbake.method.sample --help`). Default paths
(`data/`, `output/`, `env_maps/`) point into the repository (`unbake/paths.py`).

```
unbake/
  dataset.py              dataset access: items, their lighting conditions, baked assets, ground truth
  download_dataset.py     fetch the dataset from Hugging Face
  predictions.py          prediction layout and the display names of the baselines
  paths.py                default locations (data/, output/, env_maps/)
  gltf.py                 GLB reading / writing that keeps the input's structure (Glb)
  materials.py            material maps of a GLB, material correspondence between two GLBs
  uv.py                   TRELLIS.2 space (TrellisFrame), UV rasterization, voxel materials -> UV layout
  views.py                orthographic views of the baked texture (SuperMat views, visibility, fusion)
  render.py               TRELLIS.2 PBR renderer: relighting, the unlit conditioning render, material channels
  method/                 UnBake, step by step (see method/__init__.py)
    rebake.py             the rebake model: base color x SH shading with visibility, and its loss
    sampling.py           TRELLIS.2 material stage with rebake guidance
    sample.py             guided (or --no-guide) samples of every dataset input
    ensemble.py           mean of the seeds
    delight.py            texture-resolution base color: baked color / fitted shading
    supermat_views.py     SuperMat single-view roughness / metallic on 16 views, and their fusion
    roughness_metallic.py the 16 views fused into a prediction's UV layout
    blend.py              base color blend of two predictions (UnBake: 50/50 with SuperMat)
  baselines/              one script per baseline; all write the prediction layout
    common.py             textured.glb writer and texture helpers
    supermat.py, material_anything.py
    patches/              patch for the Material Anything repo
  evaluation/
    metrics.py            UV-space material metrics, image metrics
    summary.py            shared by the evaluation scripts: arguments, summaries, printed tables
    evaluate_uv.py        material accuracy in UV space
    evaluate_relit.py     relighting under held-out env maps
    diagnostics.py        scale-invariant base color MAE, per-object paired tests
  final_run.py            bookkeeping of the final run: plan, upload, verify, wipe, statistics
  figures/                figures and tables of the paper (not part of the run)
    common.py             methods shown, column titles, prediction sets, image helpers
    qualitative.py, teaser.py, materials.py, uv_maps.py, slide.py, tables.py
```

## The method

UnBake runs the TRELLIS.2 material stage conditioned on the mesh and an unlit render of its baked texture, and
guides the sampler with a rebake loss: the decoded base color times Lambertian shading under order-2 SH lighting
(fitted at every step, with visibility from shadow maps of the mesh) must reproduce the baked texture
(`method/rebake.py`, `method/sampling.py`). Three seeds are averaged (`ensemble`), the base color is recovered at
texture resolution by dividing the baked color by the fitted shading (`delight`), roughness and metallic come from
SuperMat's single-view network on 16 views fused into the UV layout (`supermat_views`, `roughness_metallic`), and the
base color is blended 50/50 in linear color with SuperMat's (`blend`). One dataset:

```sh
P=output/predictions
for s in 42 1 2; do python -m unbake.method.sample --data data/objaverse --seed $s --output $P/raw_g_s$s; done
python -m unbake.method.ensemble --members $P/raw_g_s42 $P/raw_g_s1 $P/raw_g_s2 --output $P/ens_g
python -m unbake.method.delight --prior $P/ens_g --output $P/delit_g
python -m unbake.method.supermat_views --data data/objaverse --output $P/supermat_sv16 --sm-dir ../SuperMat --ckpt-dir /tmp/supermat
python -m unbake.method.roughness_metallic --data data/objaverse --predictions $P --prior-run $P/supermat_sv16 --variants unbake=delit_g
python -m unbake.baselines.supermat --input data/objaverse --out $P/supermat --sm-dir ../SuperMat --ckpt-dir /tmp/supermat
python -m unbake.method.blend --a $P/unbake --b $P/supermat --w 0.5 --output $P/average
```

The full run with all ablations, baselines and the evaluation is in `experiments/final_run_primer.txt`.

## Prediction layout

Every method writes one folder per dataset input (an item's asset baked under one lighting), with the input's
geometry and UV layout, so both evaluations score any method the same way:

```
output/predictions/<method>/<item id>__<lighting name>/textured.glb   (+ cond.png, meta.json, ...)
```

`predictions.py` gives the baselines' folders display names (`METHOD_NAMES`); other folders are evaluated under their
folder name. The input-as-albedo reference (baked texture as base color, roughness 0.5, metallic 0) is always
included.

## Baselines

| Module | Method |
|---|---|
| `method.sample --no-guide` | TRELLIS.2 material stage without guidance (same conditioning and seed): `trellis_unguided_1024`. |
| `baselines.supermat` | SuperMat: 6 orthographic renders of the baked asset, multi-view prediction, back-projection into the UV layout and SuperMat's UV refinement. |
| `baselines.material_anything` | Material Anything in its mode for textured meshes (36 views, UV refinement); needs `patches/material_anything_skip_controlnet.patch` in the MA repo. |

## Evaluation

| Module | Purpose |
|---|---|
| `evaluation.evaluate_uv` | Material accuracy in UV space: surface-area-weighted MAE / PSNR of base color, roughness and metallic against `pbr.glb`. Predictions are matched to the ground truth face by face (mesh names, order and material numbering may differ; a different UV layout is an error). |
| `evaluation.evaluate_relit` | Relighting: prediction and ground truth rendered under the held-out env maps in `env_maps/eval/` (not used to create the dataset, scaled to the same mean luminance), 8 held-out views; LPIPS on the full frame, PSNR / SSIM / MAE on object pixels. |
| `evaluation.diagnostics` | Scale-invariant base color MAE, and per-object differences to a reference method with bootstrap intervals and Wilcoxon p-values. |

Both evaluations write one record per (item, lighting, method) and a summary to `metrics_uv.json` /
`metrics_relit.json`; missing predictions are skipped and reported. The renderer's SSAO samples are seeded per
view, so relit renders and metrics are reproducible. Normal maps are not used (smooth vertex normals for every
method).

## Figures

The figure scripts read one or more prediction sets (`--set objaverse=data/objaverse,output/predictions`) and show
the input, the baselines, UnBake and the ground truth; see `figures/common.py`. Rendered tiles are cached, so the
layout can be redone without a GPU. `figures.tables` writes the markdown and LaTeX tables from the metric files.

## Environment

- `transformers` 4.x (tested 4.57.1). 5.x renamed DINOv3's layers.
- `opencv-python-headless` 4.x (tested 4.11.0.86).
- xformers 0.0.31 on Blackwell (sm_120) dispatches to its Hopper-only FlashAttention-3 kernel;
  `method/sampling.py` turns it off.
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
