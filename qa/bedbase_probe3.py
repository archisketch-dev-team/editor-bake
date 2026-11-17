"""For each camera ray that hits material X: baked value at the exact hit UV, and the distance
to the nearest surface in front of the hit along its normal (blocker = covered surface)."""
import json, os, sys
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import barycentric_transform, intersect_point_tri

blend, raw, mat = sys.argv[sys.argv.index('--') + 1:][:3]
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.data.scenes['Scene']
fh = sc.objects['Furniture_High']; me = fh.data; mw = fh.matrix_world
names = [s.material.name if s.material else None for s in fh.material_slots]
b = lambda p: Vector((p[0], -p[2], p[1])) * 10
pos, tgt = b([9.8, 0.4, -6.8]), b([8.4, 0.15, -5.4])
fwd = (tgt - pos).normalized(); right = fwd.cross(Vector((0, 0, 1))).normalized(); up = right.cross(fwd)
dg = bpy.context.evaluated_depsgraph_get()
me.calc_loop_triangles()
bytri = {}
for t in me.loop_triangles:
    bytri.setdefault(t.polygon_index, []).append(t)
uvl = me.uv_layers['SimpleBake'].data
cache = {}
def tile(t):
    pth = os.path.join(raw, f'Furniture_High_combined.{t}.exr')
    if pth not in cache:
        im = bpy.data.images.load(pth); w, hh = im.size
        a = np.empty(w * hh * 4, np.float32); im.pixels.foreach_get(a); cache[pth] = a.reshape(hh, w, 4)
        bpy.data.images.remove(im)
    return cache[pth]
rows = []
for iy in range(-16, 17):
    for ix in range(-28, 29):
        d = (fwd + right * ix * 0.025 + up * iy * 0.025).normalized()
        h = sc.ray_cast(dg, pos, d, distance=200)
        if not (h[0] and h[4].name == 'Furniture_High' and names[me.polygons[h[3]].material_index] == mat):
            continue
        loc, nrm, f = h[1], h[2], h[3]
        lp = mw.inverted() @ loc
        val = None
        for t in bytri[f]:
            V = [me.vertices[i].co for i in t.vertices]
            if intersect_point_tri(lp, *V) is None:
                continue
            U = [Vector((*uvl[li].uv, 0)) for li in t.loops]
            uv = barycentric_transform(lp, *V, *U)
            ti = 1001 + int(uv.x // 1) + 10 * int(uv.y // 1)
            A = tile(ti); hh, w = A.shape[:2]
            val = float(A[min(int((uv.y % 1) * hh), hh - 1), min(int((uv.x % 1) * w), w - 1), :3].mean())
            break
        side = nrm if nrm.dot(d) < 0 else -nrm
        o = loc + side * 1e-4
        hb = sc.ray_cast(dg, o, side, distance=5.0)
        blk = (hb[1] - o).length * 10 if hb[0] else None  # cm
        bname = names[me.polygons[hb[3]].material_index] if hb[0] and hb[4].name == 'Furniture_High' else (hb[4].name if hb[0] else None)
        rows.append((val, blk, bname, tuple(round(c, 2) for c in loc)))
if os.environ.get('BB3_DUMP'):
    json.dump([r[0] for r in rows], open(os.environ['BB3_DUMP'], 'w'))
vals = [r for r in rows if r[0] is not None]
black = [r for r in vals if r[0] <= 0]
lit = [r for r in vals if r[0] > 0]
def blkstat(rs):
    ds = [r[1] for r in rs if r[1] is not None]
    return {'n': len(rs), 'blocked_within_50cm': len(ds), 'blk_cm_med': round(float(np.median(ds)), 3) if ds else None,
            'blk_lt_1cm': sum(1 for x in ds if x < 1), 'blocker_mats': {k: sum(1 for r in rs if r[2] == k) for k in {r[2] for r in rs}}}
print('BB3', json.dumps({'mat': mat, 'hits': len(rows), 'uv_found': len(vals), 'visible_black_share': round(len(black) / max(len(vals), 1), 3),
                         'black': blkstat(black), 'lit': blkstat(lit), 'lit_val_med': round(float(np.median([r[0] for r in lit])), 4) if lit else None,
                         'black_pts': [r[3] for r in black[:6]]}), flush=True)
