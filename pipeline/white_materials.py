"""Every material -> one shared node group 'BAKE_WHITE' (a Principled BSDF inside).

Edit the group once to change all materials: Base Color white, Metallic 0, Roughness 0.5,
no normal / bump / displacement. Per material only:
  Alpha             <- the engine group's AP input as it is (GLTF_NODE), else the old
                       Principled Alpha (link or value)
  Emission Color    <- engine 'EM' / Principled 'Emission Color' (link or value)
  Emission Strength <- engine / Principled 'Emission Strength' (link or value)
The old nodes stay in the tree, disconnected.
Run: blender -b --python white_materials.py -- <in.blend> <out.blend> [group_library.blend]
With a group library the 'BAKE_WHITE' group (and the groups it uses) is appended from it
instead of built here; other inputs of that group (e.g. 'RO') keep the group defaults.
assets/bake_white_space.blend is the space bake standard (user decision 11-17): base colour
from an AO node (Distance 7), roughness RO, windows / holes through the engine Transmission_IOR.
Furniture keeps the plain group built here. Do not merge the two or change the AO settings
without an image A/B against the current result.
"""
import os
import sys
import bpy

args = sys.argv[sys.argv.index('--') + 1:]
src, dst = args[:2]
lib = args[2] if len(args) > 2 else None
bpy.ops.wm.open_mainfile(filepath=src)


def load_group(path):
    old = bpy.data.node_groups.get('BAKE_WHITE')
    if old is not None:
        old.name = 'BAKE_WHITE_replaced'
    with bpy.data.libraries.load(path, link=False) as (a, b):
        b.node_groups = ['BAKE_WHITE']
    g = b.node_groups[0]
    g.name = 'BAKE_WHITE'
    if os.environ.get('WHITE_NO_AO', '0') == '1':
        # A/B 2026-11-18 (EB_SPACE_WHITE_NO_AO=1): plain white base colour instead of the AO node (Distance 7)
        bsdf = next(n for n in g.nodes if n.type == 'BSDF_PRINCIPLED')
        sock = bsdf.inputs['Base Color']
        for l in list(sock.links):
            g.links.remove(l)
        sock.default_value = (1.0, 1.0, 1.0, 1.0)
        for n in [n for n in g.nodes if n.type == 'AMBIENT_OCCLUSION']:
            g.nodes.remove(n)
        print('WHITE_MATERIALS group from library: AO removed, base colour white', flush=True)
    return g


def make_group():
    g = bpy.data.node_groups.get('BAKE_WHITE') or bpy.data.node_groups.new('BAKE_WHITE', 'ShaderNodeTree')
    g.nodes.clear()
    g.interface.clear()
    s = g.interface.new_socket('Alpha', in_out='INPUT', socket_type='NodeSocketFloat')
    s.default_value, s.min_value, s.max_value = 1.0, 0.0, 1.0
    g.interface.new_socket('Emission Color', in_out='INPUT', socket_type='NodeSocketColor').default_value = (0, 0, 0, 1)
    g.interface.new_socket('Emission Strength', in_out='INPUT', socket_type='NodeSocketFloat').default_value = 0.0
    g.interface.new_socket('BSDF', in_out='OUTPUT', socket_type='NodeSocketShader')
    gi, go = g.nodes.new('NodeGroupInput'), g.nodes.new('NodeGroupOutput')
    p = g.nodes.new('ShaderNodeBsdfPrincipled')
    gi.location, p.location, go.location = (-400, 0), (0, 0), (350, 0)
    p.inputs['Base Color'].default_value = (1, 1, 1, 1)
    p.inputs['Metallic'].default_value = 0.0
    p.inputs['Roughness'].default_value = 0.5
    for n in ('Alpha', 'Emission Color', 'Emission Strength'):
        g.links.new(gi.outputs[n], p.inputs[n])
    g.links.new(p.outputs['BSDF'], go.inputs['BSDF'])
    return g


def feed(tree, dst_sock, src_sock):
    """link src_sock's source into dst_sock, or copy its value"""
    if src_sock is None:
        return False
    if src_sock.is_linked:
        tree.links.new(src_sock.links[0].from_socket, dst_sock)
        return True
    v = src_sock.default_value
    if hasattr(dst_sock.default_value, '__len__'):
        dst_sock.default_value = tuple(v)[:4] if hasattr(v, '__len__') else (v, v, v, 1)
    else:
        dst_sock.default_value = float(v[0]) if hasattr(v, '__len__') else float(v)
    return False


G = load_group(lib) if lib else make_group()
st = {'materials': 0, 'alpha_linked': 0, 'emission_linked_or_on': 0, 'skipped': 0, 'group': lib or 'built'}
for mat in bpy.data.materials:
    if not mat.use_nodes or mat.node_tree is None:
        st['skipped'] += 1
        continue
    tree = mat.node_tree
    outs = [n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL']
    if not outs:
        st['skipped'] += 1
        continue
    out = next((n for n in outs if n.is_active_output), outs[0])
    eng = next((n for n in tree.nodes if n.type == 'GROUP' and n.node_tree and 'AP' in n.inputs), None)
    pri = next((n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED' and n.label != 'BAKE_WHITE'), None)
    if eng is not None:
        a_src, ec_src = eng.inputs['AP'], eng.inputs.get('EM')
        es_src = eng.inputs.get('Emission Strength')
    elif pri is not None:
        a_src, ec_src, es_src = pri.inputs['Alpha'], pri.inputs['Emission Color'], pri.inputs['Emission Strength']
    else:
        a_src = ec_src = es_src = None
    for l in list(out.inputs['Surface'].links) + list(out.inputs['Displacement'].links):
        tree.links.remove(l)
    gn = tree.nodes.new('ShaderNodeGroup')
    gn.node_tree, gn.name, gn.label = G, 'BAKE_WHITE', 'BAKE_WHITE'
    gn.location = (out.location.x - 300, out.location.y)
    st['alpha_linked'] += feed(tree, gn.inputs['Alpha'], a_src)
    l1 = feed(tree, gn.inputs['Emission Color'], ec_src)
    l2 = feed(tree, gn.inputs['Emission Strength'], es_src)
    ec = gn.inputs['Emission Color'].default_value
    if l1 or l2 or (gn.inputs['Emission Strength'].default_value > 0 and max(ec[:3]) > 0):
        st['emission_linked_or_on'] += 1
    tree.links.new(gn.outputs['BSDF'], out.inputs['Surface'])
    st['materials'] += 1
bpy.ops.wm.save_as_mainfile(filepath=dst, copy=False)
print('WHITE', dst, st)
