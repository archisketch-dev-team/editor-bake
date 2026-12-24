"""Result blend: every material shows its final bake map through ONE shared group node.

UV Map 'SimpleBake' -> Image Texture (UDIM EXR) -> group BAKE_COMBINE (Lightmap, Base
Color, Alpha) -> Material Output. Default inside the group: Emission(Lightmap).
The other meshes are hidden so only the baked surfaces are seen; view = AgX High Contrast
(the EXRs are scene-linear, so Blender shows the same look as the AgX PNGs).
Run: blender -b --python combined_result.py -- <in.blend> <out.blend> <object>=<udim_exr_path> ...
"""
import os, sys
import bpy

args = sys.argv[sys.argv.index('--') + 1:]
src, dst, pairs = args[0], args[1], [a.split('=', 1) for a in args[2:]]
bpy.ops.wm.open_mainfile(filepath=src)
scene = bpy.data.scenes['Scene']
bpy.context.window.scene = scene
targets = {n: p for n, p in pairs}
# The 652 source meshes (hide_render, but visible in the viewport) sit exactly on
# Furniture_High: the furniture showed twice in the viewport, and their materials (shared
# with Furniture_High, no 'SimpleBake' UV) showed the UV Map node red. This file only shows
# the bake result, so every other mesh is removed (the source blends keep them).
removed = 0
for o in [o for o in scene.objects if o.type == 'MESH' and o.name not in targets]:
    bpy.data.objects.remove(o, do_unlink=True); removed += 1
print('REMOVED_OTHER_MESHES', removed, flush=True)


def make_group():
    """One shared group for every material: edit it once to build the compositing shader.
    Inputs: Lightmap (the bake map), Base Color and Alpha (the material's own sources).
    Default inside: Emission(Lightmap) = the bake map only."""
    g = bpy.data.node_groups.get('BAKE_COMBINE') or bpy.data.node_groups.new('BAKE_COMBINE', 'ShaderNodeTree')
    g.nodes.clear(); g.interface.clear()
    g.interface.new_socket('Lightmap', in_out='INPUT', socket_type='NodeSocketColor').default_value = (1, 1, 1, 1)
    g.interface.new_socket('Base Color', in_out='INPUT', socket_type='NodeSocketColor').default_value = (1, 1, 1, 1)
    a = g.interface.new_socket('Alpha', in_out='INPUT', socket_type='NodeSocketFloat')
    a.default_value, a.min_value, a.max_value = 1.0, 0.0, 1.0
    g.interface.new_socket('Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
    gi, go = g.nodes.new('NodeGroupInput'), g.nodes.new('NodeGroupOutput')
    em = g.nodes.new('ShaderNodeEmission'); em.inputs['Strength'].default_value = 1.0
    gi.location, em.location, go.location = (-400, 0), (0, 0), (300, 0)
    g.links.new(gi.outputs['Lightmap'], em.inputs['Color'])
    g.links.new(em.outputs['Emission'], go.inputs['Shader'])
    return g


G = make_group()
users = {}
for n in targets:
    for s in scene.objects[n].material_slots:
        if s.material:
            users.setdefault(s.material.name, set()).add(n)
shared = [m for m, u in users.items() if len(u) > 1]
for n, path in targets.items():
    obj = scene.objects[n]
    first = path.replace('<UDIM>', '1001')
    img = bpy.data.images.load(first, check_existing=False)
    img.name = f'{n}_bake'
    img.source = 'TILED'
    img.filepath = path
    img.colorspace_settings.name = 'Linear Rec.709'
    img.reload()
    done = set()
    copies = {}
    for slot in obj.material_slots:
        m = slot.material
        if m is None or m.name in done:
            continue
        if m.name in copies:                      # same source material in another slot
            slot.material = copies[m.name]
            continue
        if m.name in shared or len({o.name for o in bpy.data.objects if o.type == 'MESH'
                                    and any(s.material == m for s in o.material_slots)}) > 1:
            # Own copy for the bake object: 279 of 287 materials are also on the 651 hidden
            # source objects, which have no 'SimpleBake' UV, so the UV Map node read red there.
            src_name = m.name
            m = m.copy(); m.name = f'{src_name}__bake'; slot.material = m
            copies[src_name] = m
        done.add(m.name)
        tree = m.node_tree
        out = next(x for x in tree.nodes if x.type == 'OUTPUT_MATERIAL' and x.is_active_output)
        for l in list(out.inputs['Surface'].links) + list(out.inputs['Displacement'].links):
            tree.links.remove(l)
        for x in [x for x in tree.nodes if x.name in ('BAKE_RESULT', 'BAKE_RESULT_UV', 'BAKE_RESULT_EMIT', 'BAKE_COMBINE')]:
            tree.nodes.remove(x)
        uvn = tree.nodes.new('ShaderNodeUVMap'); uvn.name = uvn.label = 'BAKE_RESULT_UV'; uvn.uv_map = 'SimpleBake'
        tex = tree.nodes.new('ShaderNodeTexImage'); tex.name = tex.label = 'BAKE_RESULT'; tex.image = img
        gn = tree.nodes.new('ShaderNodeGroup'); gn.node_tree = G; gn.name = gn.label = 'BAKE_COMBINE'
        uvn.location = (out.location.x - 800, out.location.y + 300)
        tex.location = (out.location.x - 600, out.location.y + 300)
        gn.location = (out.location.x - 250, out.location.y + 300)
        tree.links.new(uvn.outputs['UV'], tex.inputs['Vector'])
        tree.links.new(tex.outputs['Color'], gn.inputs['Lightmap'])
        # the engine group's own base colour (DI) and opacity (AP) sources, for compositing
        eng = next((x for x in tree.nodes if x.type == 'GROUP' and x.node_tree and 'DI' in x.inputs), None)
        for src_name, dst_name in (('DI', 'Base Color'), ('AP', 'Alpha')):
            s_ = eng.inputs.get(src_name) if eng else None
            if s_ is not None and s_.is_linked:
                tree.links.new(s_.links[0].from_socket, gn.inputs[dst_name])
            elif s_ is not None and hasattr(s_, 'default_value'):
                v = s_.default_value
                seq = hasattr(v, '__len__')
                if dst_name == 'Base Color':
                    gn.inputs[dst_name].default_value = tuple(v)[:4] if seq else (v, v, v, 1)
                else:
                    gn.inputs[dst_name].default_value = float(v[0]) if seq else float(v)
        tree.links.new(gn.outputs['Shader'], out.inputs['Surface'])
        tree.nodes.active = tex
    me_ = obj.data
    me_.uv_layers.active = me_.uv_layers['SimpleBake']
    me_.uv_layers['SimpleBake'].active_render = True     # solid-mode texture / default UV = the bake UV
    print('RESULT', n, 'materials', len(done), 'image', path, flush=True)
hidden = 0
for o in scene.objects:
    if o.type == 'MESH' and o.name not in targets and not o.hide_render:
        o.hide_render = True; o.hide_set(True); hidden += 1
vs = scene.view_settings
vs.view_transform = 'AgX'
try:
    vs.look = 'AgX - High Contrast'
except TypeError:
    vs.look = 'High Contrast'
vs.exposure = 0.0
# the render engine's compositor tree (HDRI merge, file outputs) turned every F12 render
# black / grey here: off, so a render shows the materials as they are
scene.render.use_compositing = False
bpy.ops.wm.save_as_mainfile(filepath=dst, copy=False)
print('RESULT_SAVED', dst, 'shared_materials_split', len(shared), 'other_meshes_hidden', hidden, flush=True)
