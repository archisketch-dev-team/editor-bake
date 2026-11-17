"""model_cache_key: same model at another position / rotation -> same key; UV1 or geometry
changed -> different key. The function is taken from furn_lm.py as is."""
import re, sys
import bpy
import numpy as np
from mathutils import Matrix

src = open('/tmp/chk_furn_lm.py').read()
fn = re.search(r'\ndef model_cache_key\(.*?\n(?=\n\ndef )', src, re.S).group(0)
g = {'np': np, 'MODEL_CACHE_VER': 'mc2', 'AUTO_CHART': True, 'TILE': 4096, 'MIN_TEXELS_PER_FACE': 4,
     'STRETCH_RATIO': 0.2, 'STRETCH_MAX': 0.15}
exec(fn, g)
key = g['model_cache_key']
bpy.ops.wm.open_mainfile(filepath=sys.argv[sys.argv.index('--') + 1])
o = next(o for o in bpy.context.scene.objects if o.type == 'MESH' and o.data.uv_layers and len(o.data.polygons) > 500
         and o.hide_render)
dg = bpy.context.evaluated_depsgraph_get()
me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
mw = o.matrix_world.copy()
k0 = key(me, mw)
moved = Matrix.Translation((5, -3, 1)) @ Matrix.Rotation(1.1, 4, 'Z') @ mw
k_move = key(me, moved)
k_scale = key(me, mw @ Matrix.Scale(1.2, 4))
uvl = me.uv_layers[0]
uv = np.empty(len(me.loops) * 2, np.float32); uvl.data.foreach_get('uv', uv)
uvl.data.foreach_set('uv', uv + 0.001)
k_uv = key(me, mw)
uvl.data.foreach_set('uv', uv)
me.vertices[0].co.x += 0.01
k_geo = key(me, mw)
print('KEYTEST', o.name[:30], 'move/rotate same:', k0 == k_move, '| scale differs:', k0 != k_scale,
      '| uv1 differs:', k0 != k_uv, '| geometry differs:', k0 != k_geo, flush=True)
