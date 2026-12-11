---
tags:
- 3d
- material-estimation
- glb
---

# UnBake Material Anything predictions

This dataset contains 240 validated PBR predictions for
30 objects. Each prediction corresponds to one baked-lighting
input from `JonathanSickert/unbake` at revision `21204ad97a8e6ac6d88c9a48030beefd6069b743`.

- `predictions/material_anything/<item>__<lighting>/textured.glb` contains the
  input mesh geometry and UVs with predicted base color, roughness and metallic.
- `manifest.json` maps predictions to baked inputs and evaluation ground truth.
- `versions.json` records code, model revisions, MA settings, and per-prediction runtime provenance.
- `empty-depth.diff` records the visibility fix used for the affected object's predictions.
- `evaluation/` compares Material Anything and input as albedo over the same
  240 inputs using the pinned UnBake evaluation.

Source asset terms apply. Access is limited to authorized recipients.
