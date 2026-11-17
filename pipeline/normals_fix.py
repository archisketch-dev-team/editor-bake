"""Before the bake: wind faces outward, then clean the shading normals.

1. Recalculate Outside (bmesh.ops.recalc_face_normals) on Furniture_High: consistent
   winding per connected part, pointing out. Test on the 1024 run: inside-out area that
   baked black 'front 0 / back lit' found 48 %, pillows 28 % -> 0 %, sofa 20 % -> 12 %.
2. Smart Normal Fixer (user's add-on, default settings) for the shading normals.
Run: blender -b --python normals_fix.py -- <in.blend> <out.blend> <addon_dir>
"""
import importlib.util, json, os, sys, time
import bpy, bmesh
import numpy as np

src, dst, addon_dir = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.open_mainfile(filepath=src)
scene = bpy.data.scenes['Scene']
obj = scene.objects['Furniture_High']
me = obj.data
info = {}
t0 = time.perf_counter()
n0 = np.empty(len(me.polygons) * 3, np.float32); me.polygons.foreach_get('normal', n0)
bm = bmesh.new(); bm.from_mesh(me)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
bm.to_mesh(me); bm.free(); me.update()
n1 = np.empty(len(me.polygons) * 3, np.float32); me.polygons.foreach_get('normal', n1)
flip = (n0.reshape(-1, 3) * n1.reshape(-1, 3)).sum(1) < 0
info['recalc_outside_s'] = round(time.perf_counter() - t0, 1)
info['recalc_flipped_faces'] = int(flip.sum())
att = me.attributes.get('lm_recalc_flipped') or me.attributes.new('lm_recalc_flipped', 'BOOLEAN', 'FACE')
att.data.foreach_set('value', flip.tolist())
if os.environ.get('LM_SMART_NORMALS', '1') == '1':
    spec = importlib.util.spec_from_file_location('smart_normal_fixer', os.path.join(addon_dir, '__init__.py'))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.register()
    for o in scene.objects:
        o.select_set(False)
    obj.hide_set(False); obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    t1 = time.perf_counter()
    r = bpy.ops.object.smart_smooth_normals()
    info['smart_normal_fixer'] = list(r)
    info['smart_normal_fixer_s'] = round(time.perf_counter() - t1, 1)
bpy.ops.wm.save_as_mainfile(filepath=dst, copy=False)
print('NORMALS_FIX', json.dumps(info), flush=True)
