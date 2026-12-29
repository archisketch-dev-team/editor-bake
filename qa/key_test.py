"""Cache key checks, functions taken from pipeline/furn_lm.py as they are:
model_cache_key: same model at another position / rotation -> same key; scale, UV1 or
geometry changed -> different key.
_uv2_key (legacy .npy cache): a different model with the same mesh name and loop count gets
a different key (the old key was the mesh name); UV1 change -> different key.
Run: blender -b --python key_test.py -- <blend with furniture meshes>   (exit 5 on failure)"""
import os, re, sys
import bpy
import numpy as np
from mathutils import Matrix

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline', 'furn_lm.py')).read()
g = {'np': np, 'MODEL_CACHE_VER': re.search(r"MODEL_CACHE_VER = '(\w+)'", src).group(1), 'AUTO_CHART': True,
     'TILE': 4096, 'MIN_TEXELS_PER_FACE': 4, 'STRETCH_RATIO': 0.2, 'STRETCH_MAX': 0.15,
     'UV': 'SimpleBake', 'STORED_UV2': 'UV2_Lightmap', 'UV2_KEY_VER': 'uv2k2'}
for name in ('model_cache_key', '_uv2_key'):
    exec(re.search(r'\ndef ' + name + r'\(.*?\n(?=\n\n)', src, re.S).group(0), g)
key, uv2key = g['model_cache_key'], g['_uv2_key']
bpy.ops.wm.open_mainfile(filepath=sys.argv[sys.argv.index('--') + 1])
o = next(o for o in bpy.context.scene.objects if o.type == 'MESH' and o.data.uv_layers and len(o.data.polygons) > 500
         and o.hide_render)
dg = bpy.context.evaluated_depsgraph_get()
me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
mw = o.matrix_world.copy()
k0, u0 = key(me, mw), uv2key(me)
k_move = key(me, Matrix.Translation((5, -3, 1)) @ Matrix.Rotation(1.1, 4, 'Z') @ mw)
k_scale = key(me, mw @ Matrix.Scale(1.2, 4))
uvl = me.uv_layers[0]
uv = np.empty(len(me.loops) * 2, np.float32); uvl.data.foreach_get('uv', uv)
uvl.data.foreach_set('uv', uv + 0.001)
k_uv, u_uv = key(me, mw), uv2key(me)
uvl.data.foreach_set('uv', uv)
twin = me.copy(); twin.name = me.name           # same name prefix, same loop count, other shape
twin.vertices[0].co.x += 0.01
k_geo, u_geo = key(twin, mw), uv2key(twin)
checks = {'move/rotate same': k0 == k_move, 'scale differs': k0 != k_scale, 'uv1 differs': k0 != k_uv,
          'geometry differs': k0 != k_geo, 'uv2 key: same loops other shape differs': u0 != u_geo,
          'uv2 key: uv1 differs': u0 != u_uv, 'uv2 key: stable': u0 == uv2key(me)}
print('KEYTEST', o.name[:30], len(me.loops), 'loops', checks, flush=True)
sys.exit(0 if all(checks.values()) else 5)
