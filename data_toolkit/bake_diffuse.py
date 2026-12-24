"""
Bake env-map lighting into PBR assets, producing "scanned-looking" assets with a single color texture.

For each asset and env map (randomly rotated), Cycles bakes the diffuse irradiance (direct + indirect
light, cast shadows, ambient occlusion) into the asset's own UVs. The color texture becomes
albedo * irradiance + emission, exported as an unlit glTF material. Geometry and UVs are unchanged, so each
output pairs with its PBR input.

Run from the repo root:
    /Applications/Blender.app/Contents/MacOS/Blender -b -P data_toolkit/bake_diffuse.py -- baked_env/objaverse env_maps

Reads <root>/<sha256>/pbr.glb, writes <env>_rot<deg>.glb, its linear radiance before exposure as
<env>_rot<deg>_radiance[_<material>].exr (half float, per material) and meta.json (env map, rotation, exposure)
into the same folder. Assets that already have a meta.json are skipped.
"""
import os
import sys
import glob
import json
import math
import random
import numpy as np
import bpy
import OpenImageIO as oiio

RESOLUTION = 1024   # baked texture size per material
SAMPLES = 256       # irradiance samples per texel (no denoising for bakes: noise ~ 1/sqrt(SAMPLES))

scene = bpy.context.scene


def setup():
    scene.render.engine = 'CYCLES'
    scene.cycles.max_bounces = 4
    scene.cycles.caustics_reflective = scene.cycles.caustics_refractive = False
    scene.render.bake.margin = 16
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for backend in ('OPTIX', 'CUDA', 'METAL'):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.get_devices()
        if any(d.type == backend for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == backend
            scene.cycles.device = 'GPU'
            break


def set_env_map(path, rotation_deg, strength=1.0):
    world = scene.world or bpy.data.worlds.new('World')
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    nodes.clear()
    mapping = nodes.new('ShaderNodeMapping')
    mapping.inputs['Rotation'].default_value[2] = math.radians(rotation_deg)
    env = nodes.new('ShaderNodeTexEnvironment')
    env.image = bpy.data.images.load(path, check_existing=True)
    bg = nodes.new('ShaderNodeBackground')
    bg.inputs['Strength'].default_value = strength
    links.new(nodes.new('ShaderNodeTexCoord').outputs['Generated'], mapping.inputs['Vector'])
    links.new(mapping.outputs['Vector'], env.inputs['Vector'])
    links.new(env.outputs['Color'], bg.inputs['Color'])
    links.new(bg.outputs[0], nodes.new('ShaderNodeOutputWorld').inputs['Surface'])


def bake(mats, type_, shader_fn):
    """Temporarily route each material through shader_fn(mat, bsdf, surface) -> shader socket and bake.
    Returns {mat: (H, W, 4) float array}. Blender sets alpha to 1 on every texel, baked or not: use masks()."""
    temp = {}
    for mat in mats:
        nt = mat.node_tree
        out = nt.get_output_node('CYCLES')
        surface = out.inputs['Surface'].links[0].from_socket
        bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
        before = set(nt.nodes)
        nt.links.new(shader_fn(nt, bsdf, surface), out.inputs['Surface'])
        target = nt.nodes.new('ShaderNodeTexImage')
        target.image = bpy.data.images.new('bake', RESOLUTION, RESOLUTION, float_buffer=True, alpha=True)
        target.image.generated_color = (0, 0, 0, 0)
        nt.nodes.active = target
        temp[mat] = (surface, out, set(nt.nodes) - before)
    bpy.ops.object.bake(type=type_)
    result = {}
    for mat, (surface, out, nodes) in temp.items():
        target = mat.node_tree.nodes.active
        px = np.empty(RESOLUTION * RESOLUTION * 4, dtype=np.float32)
        target.image.pixels.foreach_get(px)
        result[mat] = px.reshape(RESOLUTION, RESOLUTION, 4)
        bpy.data.images.remove(target.image)
        for n in nodes:
            mat.node_tree.nodes.remove(n)
        mat.node_tree.links.new(surface, out.inputs['Surface'])
    return result


def emission_of(input_name):
    """Shader that emits a Principled input as-is (exact, lighting independent)."""
    def fn(nt, bsdf, surface):
        em = nt.nodes.new('ShaderNodeEmission')
        src = bsdf.inputs[input_name]
        if src.is_linked:
            nt.links.new(src.links[0].from_socket, em.inputs['Color'])
        else:
            v = src.default_value
            em.inputs['Color'].default_value = tuple(v) if hasattr(v, '__len__') else (v, v, v, 1)
        return em.outputs[0]
    return fn


def irradiance(nt, bsdf, surface):  # noqa: same signature as emission_of's shaders
    """Camera (bake) rays see white diffuse with the normal map, so metals get valid irradiance too;
    all other rays see the real material, keeping shadows and color bleeding correct."""
    diffuse = nt.nodes.new('ShaderNodeBsdfDiffuse')
    diffuse.inputs['Color'].default_value = (1, 1, 1, 1)
    if bsdf.inputs['Normal'].is_linked:
        nt.links.new(bsdf.inputs['Normal'].links[0].from_socket, diffuse.inputs['Normal'])
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(nt.nodes.new('ShaderNodeLightPath').outputs['Is Camera Ray'], mix.inputs['Fac'])
    nt.links.new(surface, mix.inputs[1])
    nt.links.new(diffuse.outputs[0], mix.inputs[2])
    return mix.outputs[0]


def original(nt, bsdf, surface):  # noqa: same signature as emission_of's shaders
    """The material as is; an EMIT bake of it gives its emission (color * strength)."""
    return surface


def white(nt, bsdf, surface):  # noqa: same signature as emission_of's shaders
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (1, 1, 1, 1)
    return em.outputs[0]


def masks(mats):
    """(covered, filled) {mat: (H, W) bool}: texels inside the UV islands, and those plus the bake margin.
    Empty texture space stays black in a bake but gets alpha 1, so alpha can't tell them apart."""
    margin = scene.render.bake.margin
    filled = bake(mats, 'EMIT', white)
    scene.render.bake.margin = 0
    covered = bake(mats, 'EMIT', white)
    scene.render.bake.margin = margin
    return {m: covered[m][..., 0] > 0.5 for m in mats}, {m: filled[m][..., 0] > 0.5 for m in mats}


def exposure_for(radiance):
    """Scale mapping the 99.9th percentile of the covered texels' values to 0.8: headroom, almost nothing clips."""
    return 0.8 / max(float(np.percentile(radiance, 99.9)), 1e-6)


def write_radiance(colors, path_stem):
    """Linear radiance {mat: (H, W, 3)} as half-float EXRs, one per material (suffix only if several)."""
    for m, rgb in colors.items():
        path = path_stem + ('' if len(colors) == 1 else '_' + bpy.path.clean_name(m.name)) + '.exr'
        spec = oiio.ImageSpec(rgb.shape[1], rgb.shape[0], 3, 'half')
        spec.attribute('compression', 'zip')
        out = oiio.ImageOutput.create(path)
        out.open(path, spec)
        out.write_image(np.ascontiguousarray(rgb[::-1], dtype=np.float32))   # Blender rows are bottom-up
        out.close()


def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def export_unlit(meshes, mats, textures, path):
    """Swap every material for an unlit one showing its baked texture, export, swap back."""
    unlit = {}
    for mat in mats:
        name, mat.name = mat.name, mat.name + '_pbr'   # baked material takes over the original name
        u = bpy.data.materials.new(name)
        u.use_nodes = True
        nt = u.node_tree
        nt.nodes.clear()
        tex = nt.nodes.new('ShaderNodeTexImage')
        tex.image = textures[mat]
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        if tex.image.alpha_mode != 'NONE':
            # keep alpha cutouts (glTF MASK, imported as CLIP) as cutouts
            u.blend_method = 'CLIP' if mat.blend_method == 'CLIP' else 'BLEND'
            u.alpha_threshold = mat.alpha_threshold
            mix = nt.nodes.new('ShaderNodeMixShader')
            nt.links.new(tex.outputs['Alpha'], mix.inputs['Fac'])
            nt.links.new(nt.nodes.new('ShaderNodeBsdfTransparent').outputs[0], mix.inputs[1])
            nt.links.new(tex.outputs['Color'], mix.inputs[2])
            nt.links.new(mix.outputs[0], out.inputs['Surface'])
        else:
            nt.links.new(tex.outputs['Color'], out.inputs['Surface'])   # -> KHR_materials_unlit
        unlit[mat] = u
    slots = [s for o in meshes for s in o.material_slots if s.material in unlit]
    originals = [s.material for s in slots]
    for s in slots:
        s.material = unlit[s.material]
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB')
    for s, m in zip(slots, originals):
        s.material = m
    for mat, u in unlit.items():
        name = u.name
        bpy.data.materials.remove(u)
        mat.name = name


def load_asset(path):
    """Import a glb and select its bakeable meshes (UVs, only Principled materials).
    Returns (meshes, materials sorted by name)."""
    bpy.ops.import_scene.gltf(filepath=path)
    # faceless meshes (points / lines) can't be baked; check_object (trimesh) skips them too
    meshes = [o for o in scene.objects if o.type == 'MESH' and o.data.uv_layers and o.data.polygons]
    mats = {s.material for o in meshes for s in o.material_slots
            if s.material and s.material.use_nodes
            and any(n.type == 'BSDF_PRINCIPLED' for n in s.material.node_tree.nodes)}
    meshes = [o for o in meshes if all(s.material in mats for s in o.material_slots)]
    if not meshes:
        raise ValueError('no mesh with UVs and Principled materials')
    bpy.ops.object.select_all(action='DESELECT')
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    return meshes, sorted(mats, key=lambda m: m.name)


def make_textures(colors, covered, alpha, exposure):
    """{mat: linear (H, W, 3) color} -> {mat: packed sRGB image}, with alpha only where the material has it."""
    textures = {}
    for m, color in colors.items():
        has_alpha = bool((alpha[m][..., 0][covered[m]] < 0.99).any())
        rgba = np.concatenate([to_srgb(color * exposure), alpha[m][..., :1]], axis=-1)
        img = bpy.data.images.new(m.name, RESOLUTION, RESOLUTION, alpha=has_alpha)
        img.alpha_mode = 'STRAIGHT' if has_alpha else 'NONE'
        img.pixels.foreach_set(rgba.astype(np.float32).ravel())
        img.pack()
        textures[m] = img
    return textures


def process(asset, env_maps, out_dir):
    global scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    setup()
    meshes, mats = load_asset(asset)

    scene.cycles.samples = 1
    albedo = bake(mats, 'EMIT', emission_of('Base Color'))
    alpha = bake(mats, 'EMIT', emission_of('Alpha'))
    emission = bake(mats, 'EMIT', original)
    covered, _ = masks(mats)
    scene.cycles.samples = SAMPLES
    scene.render.bake.use_pass_direct = scene.render.bake.use_pass_indirect = True
    scene.render.bake.use_pass_color = True

    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(os.path.basename(out_dir))
    meta = []
    for env in env_maps:
        rotation = rng.uniform(0, 360)
        name = f'{os.path.splitext(os.path.basename(env))[0]}_rot{int(rotation):03d}'
        set_env_map(env, rotation)
        irr = bake(mats, 'DIFFUSE', irradiance)
        color = {m: albedo[m][..., :3] * irr[m][..., :3] + emission[m][..., :3] for m in mats}
        # One exposure per bake so the 8-bit texture doesn't clip
        exposure = exposure_for(np.concatenate([color[m][covered[m]].ravel() for m in mats]))
        write_radiance(color, os.path.join(out_dir, f'{name}_radiance'))

        textures = make_textures(color, covered, alpha, exposure)
        export_unlit(meshes, mats, textures, os.path.join(out_dir, f'{name}.glb'))
        for img in textures.values():
            bpy.data.images.remove(img)
        meta.append({'name': name, 'env_map': os.path.basename(env), 'rotation_deg': rotation,
                     'exposure': exposure})

    with open(os.path.join(out_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)


def env_maps_in(env_dir):
    return sorted(glob.glob(os.path.join(env_dir, '*.exr')) + glob.glob(os.path.join(env_dir, '*.hdr')))


if __name__ == '__main__':
    root, env_dir = sys.argv[sys.argv.index('--') + 1:][:2]
    for asset in sorted(glob.glob(os.path.join(root, '*', 'pbr.glb'))):
        if not os.path.exists(os.path.join(os.path.dirname(asset), 'meta.json')):
            print(f'Baking {asset}', flush=True)
            try:
                process(asset, env_maps_in(env_dir), os.path.dirname(asset))
            except Exception as e:   # one bad asset must not stop the run
                print(f'  failed: {asset}: {e!r}', flush=True)
