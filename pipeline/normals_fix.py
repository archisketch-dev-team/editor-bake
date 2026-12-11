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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import orient_parts  # noqa: E402

src, dst, addon_dir = sys.argv[sys.argv.index('--') + 1:]
# Faces per bmesh batch. The whole 20M-face office mesh in one bmesh passed the 18.4 GB memory limit and sat
# throttled (1p-kTB62TB6DyX4-mV4jFA); a batch holds whole furniture pieces, so no connected part is cut.
BATCH = int(os.environ.get('LM_NORMALS_BATCH_FACES', 2_000_000))
bpy.ops.wm.open_mainfile(filepath=src)
scene = bpy.data.scenes['Scene']
obj = scene.objects['Furniture_High']
me = obj.data
info = {}
t0 = time.perf_counter()
nf, nl = len(me.polygons), len(me.loops)
n0 = np.empty(nf * 3, np.float32); me.polygons.foreach_get('normal', n0)
ls = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', ls)
lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
cv = np.empty(nl, np.int32); me.loops.foreach_get('vertex_index', cv)
co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
if 'lm_piece' in me.attributes:
    piece = np.empty(nf, np.int32); me.attributes['lm_piece'].data.foreach_get('value', piece)
else:
    piece = np.zeros(nf, np.int32)


def outside_flips(faces):
    """Faces (of this batch) that Recalculate Outside turns over, on a copy holding only these faces."""
    cnt = lt[faces]
    loops = np.repeat(ls[faces] - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
    used, newv = np.unique(cv[loops], return_inverse=True)
    tmp = bpy.data.meshes.new('normals_batch')
    tmp.vertices.add(len(used)); tmp.vertices.foreach_set('co', co[used].ravel())
    tmp.loops.add(len(loops)); tmp.loops.foreach_set('vertex_index', newv.astype(np.int32).ravel())
    tmp.polygons.add(len(faces))
    tmp.polygons.foreach_set('loop_start', np.r_[0, np.cumsum(cnt)[:-1]].astype(np.int32))
    tmp.polygons.foreach_set('loop_total', cnt.astype(np.int32))
    tmp.update(calc_edges=True)
    bm = bmesh.new(); bm.from_mesh(tmp)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(tmp); bm.free()
    # turned over = the second corner changed (a reversal keeps the first corner). Read from the winding, not the
    # normal: a zero-area face has no normal but bmesh still turns it with its part.
    after = np.empty(len(loops), np.int32); tmp.loops.foreach_get('vertex_index', after)
    bpy.data.meshes.remove(tmp)
    second = np.r_[0, np.cumsum(cnt)[:-1]] + 1
    return faces[after[second] != newv.ravel()[second]]


order = np.argsort(piece, kind='stable')
cuts = np.flatnonzero(np.diff(piece[order])) + 1               # batches end on a piece boundary
starts, flips = [0], []
for c in cuts:
    if c - starts[-1] >= BATCH:
        starts.append(int(c))
starts.append(nf)
for a, b in zip(starts[:-1], starts[1:]):
    flips.append(outside_flips(order[a:b]))
flipped = np.concatenate(flips) if flips else np.zeros(0, np.int64)
info['batches'] = len(starts) - 1
# turn those faces over in place (corner attributes move with their corners)
del cv
orient_parts.reverse_faces(me, flipped)
n1 = np.empty(nf * 3, np.float32); me.polygons.foreach_get('normal', n1)
flip = (n0.reshape(-1, 3) * n1.reshape(-1, 3)).sum(1) < 0
turned = np.zeros(nf, bool); turned[flipped] = True
area = np.empty(nf, np.float32); me.polygons.foreach_get('area', area)
# a turned face whose normal reads unchanged must be a zero-area face (its normal is only a fallback)
if (flip & ~turned).any() or (turned & ~flip & (area > 1e-9)).any():
    raise SystemExit(f'NORMALS_FIX error: {len(flipped)} faces turned, {int(flip.sum())} read back turned')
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
