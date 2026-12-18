"""Hashes of the furniture unwrap result, to compare a cold (cache filling) and a warm run.
Run: blender -b --python unwrap_hash.py -- <furn_unwrap_high.blend> [out.json]"""
import hashlib, json, sys
import bpy
import numpy as np

args = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.open_mainfile(filepath=args[0])
me = bpy.data.objects['Furniture_High'].data


def h(*arrs):
    x = hashlib.sha1()
    for a in arrs:
        x.update(np.ascontiguousarray(a).tobytes())
    return x.hexdigest()[:16]


def get(coll, attr, n, dt, k=1):
    a = np.empty(n * k, dt); coll.foreach_get(attr, a)
    return a


co = get(me.vertices, 'co', len(me.vertices), np.float32, 3)
lv = get(me.loops, 'vertex_index', len(me.loops), np.int32)
mi = get(me.polygons, 'material_index', len(me.polygons), np.int32)
res = {'faces': len(me.polygons), 'materials_used': int(len(np.unique(mi))),
       'geometry': h(co, lv), 'material_index': h(mi)}
for name in ('UV2_Model', 'SimpleBake'):
    if name in me.uv_layers:
        res[name] = h(get(me.uv_layers[name].data, 'uv', len(me.loops), np.float32, 2))
if 'lm_piece' in me.attributes:
    res['pieces'] = int(get(me.attributes['lm_piece'].data, 'value', len(me.polygons), np.int32).max()) + 1
print('UNWRAP_HASH', json.dumps(res), flush=True)
if len(args) > 1:
    json.dump(res, open(args[1], 'w'), indent=1)
