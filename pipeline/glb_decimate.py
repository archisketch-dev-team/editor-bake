"""Last resort for a render copy the LOD tools cannot bring under the limit: Blender decimate (collapse).

  blender -b --factory-startup --python-exit-code 1 --python glb_decimate.py -- in.glb out.glb triangles

Prints 'DECIMATED <triangles>'. The material list of the source is put back afterwards: Blender writes only the
materials still in use, and the renderer finds a material by its name and place.
"""
import json
import struct
import sys

import bpy

source, made, target = sys.argv[sys.argv.index('--') + 1:]
target = int(target)


def read_glb(path):
    data = open(path, 'rb').read()
    length = struct.unpack('<I', data[12:16])[0]
    return json.loads(data[20:20 + length]), data[20 + length:]


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=source, merge_vertices=True)
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']


def count():
    return sum(len(p.vertices) - 2 for m in {o.data for o in meshes} for p in m.polygons)


for _ in range(2):
    now = count()
    if now <= target:
        break
    done = set()
    for o in meshes:
        if o.data in done:
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        done.add(o.data)
        bpy.context.view_layer.objects.active = o
        mod = o.modifiers.new('d', 'DECIMATE')
        mod.ratio = max(target / now * 0.98, 0.001)
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
bpy.ops.export_scene.gltf(filepath=made, export_format='GLB', export_apply=False, export_draco_mesh_compression_enable=False)

# The source's material names in the source's order. A material Blender dropped comes back as a bare name.
wanted = [m.get('name') for m in read_glb(source)[0].get('materials', [])]
doc, rest = read_glb(made)
left = list(enumerate(doc.get('materials', [])))
materials, moved = [], {}
for name in wanted:
    found = next((pair for pair in left if pair[1].get('name') == name), None)
    if found:
        left.remove(found)
        moved[found[0]] = len(materials)
    materials.append(found[1] if found else {'name': name} if name is not None else {})
for old, material in left:   # a material without a name in the source: Blender made one up
    moved[old] = len(materials)
    materials.append(material)
if materials:
    doc['materials'] = materials
    for mesh in doc['meshes']:
        for prim in mesh['primitives']:
            if 'material' in prim:
                prim['material'] = moved[prim['material']]
    text = json.dumps(doc, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    with open(made, 'wb') as out:
        out.write(struct.pack('<4sII', b'glTF', 2, 20 + len(text) + len(rest)) + struct.pack('<I4s', len(text), b'JSON')
                  + text + rest)
print('DECIMATED', count())
