"""Furniture_High faces whose Combined bake is exactly 0 (front side never lit).
Samples the raw 64 spp EXR at each face's UV centroid on 'SimpleBake'.
Run: blender -b --python black_faces.py -- <blend> <exr_dir>
"""
import collections, json, os, sys
import bpy
import numpy as np

blend, exr_dir = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.open_mainfile(filepath=blend)
obj = bpy.data.objects['Furniture_High']
me = obj.data
nf = len(me.polygons)
uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers['SimpleBake'].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
ls = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', ls)
lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
area = np.empty(nf, np.float32); me.polygons.foreach_get('area', area)
mi = np.empty(nf, np.int32); me.polygons.foreach_get('material_index', mi)
cu = np.add.reduceat(uv[:, 0], ls) / lt
cv = np.add.reduceat(uv[:, 1], ls) / lt
tile = 1001 + np.floor(cu).astype(int) + 10 * np.floor(cv).astype(int)
val = np.full(nf, -1.0, np.float32)
for t in np.unique(tile):
    p = os.path.join(exr_dir, f'Furniture_High_combined.{t}.exr')
    if not os.path.exists(p):
        continue
    im = bpy.data.images.load(p)
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, 4)
    bpy.data.images.remove(im)
    s = tile == t
    x = np.clip(((cu[s] % 1) * w).astype(int), 0, w - 1)
    y = np.clip(((cv[s] % 1) * h).astype(int), 0, h - 1)   # Blender pixels: row 0 = bottom = v 0
    val[s] = a[y, x, :3].mean(1)
black = val == 0
med = float(np.median(val[val > 0]))
res0 = {'dark_lt_5pct_median_faces': round(float((val < 0.05 * med).mean()), 4),
        'dark_lt_5pct_median_area': round(float(area[val < 0.05 * med].sum() / area.sum()), 4)}
res = {'faces': nf, 'black_faces': int(black.sum()), 'black_face_share': round(float(black.mean()), 4),
       'black_area_share': round(float(area[black].sum() / area.sum()), 4),
       'no_tile_file': int((val < 0).sum()), **res0}
by = collections.Counter()
by_area = collections.Counter()
tot_area = collections.Counter()
for m, a_, b in zip(mi, area, black):
    tot_area[m] += float(a_)
    if b:
        by[m] += 1
        by_area[m] += float(a_)
names = [s.material.name if s.material else None for s in obj.material_slots]
res['top_materials'] = [(names[m], by[m], round(by_area[m] / tot_area[m], 3)) for m, _ in by_area.most_common(15)]
# The two sides: cast from each black face centre along +normal / -normal.
dg = bpy.context.evaluated_depsgraph_get()
cen = np.empty(nf * 3, np.float32); me.polygons.foreach_get('center', cen); cen = cen.reshape(-1, 3)
nrm = np.empty(nf * 3, np.float32); me.polygons.foreach_get('normal', nrm); nrm = nrm.reshape(-1, 3)
mw = np.array(obj.matrix_world, np.float32)
idx = np.flatnonzero(black)
rng = np.random.default_rng(0)
sample = rng.choice(idx, size=min(400, len(idx)), replace=False) if len(idx) else idx
from mathutils import Vector
front_hit = back_hit = 0
sc = bpy.context.scene
for i in sample:
    c = Vector((mw[:3, :3] @ cen[i] + mw[:3, 3]).tolist())
    n = Vector((mw[:3, :3] @ nrm[i]).tolist()).normalized()
    if sc.ray_cast(dg, c + n * 0.002, n, distance=3.0)[0]:
        front_hit += 1
    if sc.ray_cast(dg, c - n * 0.002, -n, distance=3.0)[0]:
        back_hit += 1
res['sample_black_faces'] = int(len(sample))
res['front_blocked_within_30cm'] = front_hit
res['back_blocked_within_30cm'] = back_hit
# Inside-out test per material: normal pointing toward the material's own centroid.
cw = cen @ mw[:3, :3].T + mw[:3, 3]
nw = nrm @ mw[:3, :3].T
inward = {}
for m, _ in by_area.most_common(15):
    s = mi == m
    g = (cw[s] * area[s, None]).sum(0) / area[s].sum()
    d = ((g - cw[s]) * nw[s]).sum(1) > 0
    inward[names[m]] = {'faces': int(s.sum()), 'inward_share': round(float(d.mean()), 3),
                        'inward_share_black': round(float(d[black[s]].mean()), 3) if black[s].any() else None,
                        'black_share_inward': round(float(black[s][d].mean()), 3) if d.any() else None,
                        'black_share_outward': round(float(black[s][~d].mean()), 3) if (~d).any() else None}
res['inward'] = inward
s_all = ~np.isin(mi, [m for m, _ in by_area.most_common(15)])
res['other_materials_black_share'] = round(float(black[s_all].mean()), 4)
# Old 128 spp run (same UV2): front light pass vs flipped-normal light_b pass on the black faces.
old = os.environ.get('OLD_DIR')
if old:
    fv = np.full(nf, -1.0, np.float32); bv = np.full(nf, -1.0, np.float32)
    for t in np.unique(tile):
        for name, arr in (('light', fv), ('light_b', bv)):
            p = os.path.join(old, f'furnhi_{name}.{t}.exr')
            if not os.path.exists(p):
                continue
            im = bpy.data.images.load(p); w, h = im.size
            a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, 4)
            bpy.data.images.remove(im)
            s = tile == t
            x = np.clip(((cu[s] % 1) * w).astype(int), 0, w - 1); y = np.clip(((cv[s] % 1) * h).astype(int), 0, h - 1)
            arr[s] = a[y, x, :3].mean(1)
    b = black & (fv >= 0) & (bv >= 0)
    res['old_on_black_faces'] = {'n': int(b.sum()),
                                 'front_zero_share': round(float((fv[b] == 0).mean()), 4),
                                 'back_lit_share': round(float((bv[b] > 0).mean()), 4),
                                 'front_zero_and_back_lit': round(float(((fv[b] == 0) & (bv[b] > 0)).mean()), 4),
                                 'both_zero': round(float(((fv[b] == 0) & (bv[b] == 0)).mean()), 4)}
    nb = (~black) & (fv >= 0)
    res['old_front_zero_on_nonblack'] = round(float((fv[nb] == 0).mean()), 4)
    per = {}
    for nm in ('M.001', 'B.002', 'material_08.005', 'Blanket', 'lambert1.003'):
        if nm not in names:
            continue
        s = (mi == names.index(nm)) & black & (fv >= 0)
        ss = mi == names.index(nm)
        lo = cw[ss].min(0); hi = cw[ss].max(0)
        per[nm] = {'black_faces': int(s.sum()), 'front0_back_lit': round(float(((fv[s] == 0) & (bv[s] > 0)).mean()), 3),
                   'both0': round(float(((fv[s] == 0) & (bv[s] == 0)).mean()), 3),
                   'bbox_world_m': [[round(float(x) * 0.1, 2) for x in lo], [round(float(x) * 0.1, 2) for x in hi]]}
    res['per_material_old'] = per
# UV size of each face in texels (1024 px tiles): degenerate UV faces are never rasterised.
u = uv[:, 0]; v = uv[:, 1]
x0 = np.repeat(u[ls], lt); y0 = np.repeat(v[ls], lt)
li = np.arange(len(uv)); nxt = li + 1
end = np.repeat(ls + lt, lt); nxt[nxt == end] = np.repeat(ls, lt)[nxt == end]
cross = (u - x0) * (v[nxt] - y0) - (u[nxt] - x0) * (v - y0)
uv_area = np.abs(np.add.reduceat(cross, ls)) * 0.5 * 1024 * 1024
q = lambda a: [round(float(x), 3) for x in np.percentile(a, [10, 50, 90])] if len(a) else None
res['uv_texels_p10_50_90'] = {'black': q(uv_area[black]), 'other': q(uv_area[~black])}
res['black_with_uv_lt_0_5_texel'] = round(float((uv_area[black] < 0.5).mean()), 4)
res['other_with_uv_lt_0_5_texel'] = round(float((uv_area[~black] < 0.5).mean()), 4)
res['black_area_share_uv_ge_1_texel'] = round(float(area[black & (uv_area >= 1)].sum() / area.sum()), 4)
print('BLACK', json.dumps(res, ensure_ascii=False), flush=True)
