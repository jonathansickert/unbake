"""The UnBake pipeline, one module per step (per-asset functions; the dataset scripts are in scripts/pipeline/,
the whole pipeline on one asset in main.py):

    rebake.py              the rebake model: base color x SH shading with visibility, and its loss
    sampling.py            TRELLIS.2 material samples, guided by the rebake loss
    ensemble.py            mean of the seeds
    delight.py             texture-resolution base color: baked color / fitted shading
    supermat_views.py      SuperMat single-view roughness / metallic on 16 views
    roughness_metallic.py  the 16 views fused into the UV layout
    blend.py               50/50 base color blend with SuperMat
"""
