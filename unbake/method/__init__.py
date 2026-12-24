"""The UnBake method: rebake-guided TRELLIS.2 sampling, seed ensemble, de-lighting, SuperMat roughness / metallic
fusion and the base color blend with SuperMat. The steps, in order:

    sample.py              TRELLIS.2 material samples, guided by the rebake loss (rebake.py, sampling.py)
    ensemble.py            mean of the seeds
    delight.py             texture-resolution base color: baked color / fitted shading
    supermat_views.py      SuperMat single-view roughness / metallic on 16 views
    roughness_metallic.py  the 16 views fused into the UV layout
    blend.py               50/50 base color blend with SuperMat
"""
