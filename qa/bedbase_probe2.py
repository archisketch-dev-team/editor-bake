"""Why does material_05.004 (bed base) show few written texels? For the faces the QA camera
sees: pixel centres inside each UV triangle (0 = sub-texel face), raw value / alpha at those
pixels, and whether the face normal points at the camera (back face = inside-out)."""
import collections, json, os, sys
import bpy
import numpy as np
from mathutils import Vector

blend, raw, mat = sys.argv[sys.argv.index('--') + 1:][:3]
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.data.scenes['Scene']
fh = sc.objects['Furniture_High']; me = fh.data
names = [s.material.name if s.material else None for s in fh.material_slots]
b = lambda p: Vector((p[0], -p[2], p[1])) * 10
pos, tgt = b([9.8, 0.4, -6.8]), b([8.4, 0.15, -5.4])
fwd = (tgt - pos).normalized(); right = fwd.cross(Vector((0, 0, 1))).normalized(); up = right.cross(fwd)
dg = bpy.context.evaluated_depsgraph_get()
faces = {}
for iy in range(-16, 17):
    for ix in range(-28, 29):
        d = (fwd + right * ix * 0.025 + up * iy * 0.025).normalized()
        h = sc.ray_cast(dg, pos, d, distance=200)
        if h[0] and h[4].name == 'Furniture_High' and names[me.polygons[h[3]].material_index] == mat:
            faces.setdefault(h[3], []).append(float(h[2].dot(-d)))
me.calc_loop_triangles()
tris = collections.defaultdict(list)
for t in me.loop_triangles:
    if t.polygon_index in faces:
        tris[t.polygon_index].append(t.loops[:])
uvl = me.uv_layers['SimpleBake'].data
attr = {a.name for a in me.attributes}
sheet = me.attributes['lm_sheet'].data if 'lm_sheet' in attr else None
cache = {}
def tile(t):
    pth = os.path.join(raw, f'Furniture_High_combined.{t}.exr')
    if pth not in cache:
        im = bpy.data.images.load(pth); w, hh = im.size
        a = np.empty(w * hh * 4, np.float32); im.pixels.foreach_get(a); cache[pth] = a.reshape(hh, w, 4)
        bpy.data.images.remove(im)
    return cache[pth]
rows = []
for f, dots in faces.items():
    p = me.polygons[f]
    n_px = n_nz = n_a0 = 0; vals = []
    for lt in tris[f]:
        uv = np.array([uvl[li].uv[:] for li in lt])
        t = 1001 + int(uv[:, 0].mean() // 1) + 10 * int(uv[:, 1].mean() // 1)
        A = tile(t); hh, w = A.shape[:2]
        q = (uv % 1) * [w, hh]
        x0, y0 = np.floor(q.min(0)).astype(int); x1, y1 = np.ceil(q.max(0)).astype(int)
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        P = np.stack([xs.ravel(), ys.ravel()], 1)
        def side(a, b_): return (b_[0] - a[0]) * (P[:, 1] - a[1]) - (b_[1] - a[1]) * (P[:, 0] - a[0])
        s = np.stack([side(q[0], q[1]), side(q[1], q[2]), side(q[2], q[0])], 1)
        inside = (s >= 0).all(1) | (s <= 0).all(1)
        P = P[inside].astype(int)
        P = P[(P[:, 0] < w) & (P[:, 1] < hh)]
        px = A[P[:, 1], P[:, 0]]
        n_px += len(px); n_nz += int((px[:, :3].mean(1) > 0).sum()); n_a0 += int((px[:, 3] <= 0).sum())
        vals += list(px[:, :3].mean(1))
    rows.append({'f': f, 'area_cm2': p.area * 100, 'hits': len(dots), 'front': float(np.mean([d > 0 for d in dots])),
                 'px': n_px, 'nz': n_nz, 'a0': n_a0, 'med': float(np.median(vals)) if vals else None,
                 'sheet': bool(sheet[f].value) if sheet else None})
H = sum(r['hits'] for r in rows)
def share(cond): return round(sum(r['hits'] for r in rows if cond(r)) / max(H, 1), 3)
out = {'faces': len(rows), 'ray_hits': H,
       'hit_share_subtexel(px=0)': share(lambda r: r['px'] == 0),
       'hit_share_backface': share(lambda r: r['front'] < 0.5),
       'hit_share_all_black(px>0,nz=0)': share(lambda r: r['px'] > 0 and r['nz'] == 0),
       'hit_share_ok': share(lambda r: r['nz'] > 0),
       'hit_share_sheet': share(lambda r: r['sheet']),
       'px_total': sum(r['px'] for r in rows), 'px_nonzero': sum(r['nz'] for r in rows), 'px_alpha0': sum(r['a0'] for r in rows),
       'area_cm2_med': round(float(np.median([r['area_cm2'] for r in rows])), 3),
       'black_back': share(lambda r: r['px'] > 0 and r['nz'] == 0 and r['front'] < 0.5),
       'sample_black': sorted([r for r in rows if r['px'] > 0 and r['nz'] == 0], key=lambda r: -r['hits'])[:5]}
print('BB2', json.dumps(out), flush=True)
