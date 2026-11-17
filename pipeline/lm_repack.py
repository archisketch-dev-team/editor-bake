"""Fast re-pack of the furniture lightmap UV (no reload, no unwrap, no de-duplication).

Works on the unwrap blend (furn_unwrap_high.blend) through the per-face 'lm_piece' id that
furn_lm.py writes: each piece's current block is normalised back to 0-1 and the blocks are
sized and shelf-packed again (same rules as furn_lm.block_pack):
    side = sqrt(max(surface / UV fill, faces * MIN_TEXELS / PX_PER_CM^2)) * PX_PER_CM
plus a THIN-PART boost: a 1 cm lamp neck at 1 texel/cm is an island 1-3 texels wide; the
bake margin and the fill then mix it with its neighbours and it reads black. The block is
enlarged until the piece's thin islands (area-weighted 10th percentile of the island's
short side) are MIN_ISLAND_PX wide, up to MAX_BOOST times.
Run: blender -b --python lm_repack.py -- <in_unwrap.blend> <out_unwrap.blend>
Env: LM_TILE (4096), LM_PX_PER_CM (1.0), LM_MIN_TEXELS_PER_FACE (4), LM_MIN_ISLAND_PX (6),
     LM_MAX_BOOST (4), LM_MAX_TILES (8)
"""
import json, math, os, sys, time
import bpy
import numpy as np

src, dst = sys.argv[sys.argv.index('--') + 1:]
TILE = int(os.environ.get('LM_TILE', 4096))
PX_PER_CM = float(os.environ.get('LM_PX_PER_CM', 1.0))
MIN_TEXELS = float(os.environ.get('LM_MIN_TEXELS_PER_FACE', 4))
MIN_ISLAND_PX = float(os.environ.get('LM_MIN_ISLAND_PX', 6))
MAX_BOOST = float(os.environ.get('LM_MAX_BOOST', 4))
MAX_TILES = int(os.environ.get('LM_MAX_TILES', 8))
GAP = 8
UNIT_CM = 10.0
t0 = time.perf_counter()
bpy.ops.wm.open_mainfile(filepath=src)
obj = bpy.data.objects['Furniture_High']; me = obj.data; nf = len(me.polygons)
pid = np.empty(nf, np.int32); me.attributes['lm_piece'].data.foreach_get('value', pid)
ls = np.empty(nf, np.int64); me.polygons.foreach_get('loop_start', ls)
lt = np.empty(nf, np.int64); me.polygons.foreach_get('loop_total', lt)
area = np.empty(nf, np.float32); me.polygons.foreach_get('area', area); cm2 = area * UNIT_CM * UNIT_CM
uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers['SimpleBake'].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
lp = np.repeat(pid, lt)                                       # piece per loop
npc = int(pid.max()) + 1
# piece UV bbox (its old block) -> normalise to 0-1 by the larger side
lo = np.full((npc, 2), np.inf); hi = np.full((npc, 2), -np.inf)
np.minimum.at(lo, lp, uv); np.maximum.at(hi, lp, uv)
ext = np.maximum((hi - lo).max(1), 1e-9)
un = (uv - lo[lp]) / ext[lp, None]
if 'UV2_Model' in me.uv_layers:
    # the model's own UV2 (model cache): the atlas is built from it, never from the
    # previous atlas, and UV2 itself is not edited here
    mu = np.empty(len(me.loops) * 2, np.float32); me.uv_layers['UV2_Model'].data.foreach_get('uv', mu)
    un = mu.reshape(-1, 2).astype(np.float64)
# UV area per face (normalised) via fan triangles
li = np.arange(len(uv)); first = np.repeat(ls, lt); nxt = li + 1
end = np.repeat(ls + lt, lt); nxt[nxt == end] = first[nxt == end]
cr = (un[li, 0] - un[first, 0]) * (un[nxt, 1] - un[first, 1]) - (un[nxt, 0] - un[first, 0]) * (un[li, 1] - un[first, 1])
fuv = np.abs(np.add.reduceat(cr, ls)) * 0.5
fill = np.bincount(pid, fuv, npc)
surf = np.bincount(pid, cm2, npc)
faces = np.bincount(pid, minlength=npc)


def stretch_share(sel_faces):
    """Surface share whose UV density is under 1/5 of the piece's (area-weighted) median:
    a reused UV that squeezes big faces into slivers (wardrobe doors: 1.2 m2 triangles on a
    few texels next to the dark interior) bakes black streaks."""
    d = fuv[sel_faces] / np.maximum(cm2[sel_faces], 1e-9)
    w = cm2[sel_faces]
    o = np.argsort(d); c = np.cumsum(w[o]) / max(w.sum(), 1e-9)
    med = d[o][min(np.searchsorted(c, 0.5), len(o) - 1)]
    return float(w[d < 0.2 * med].sum() / max(w.sum(), 1e-9))


STRETCH_MAX = float(os.environ.get('LM_STRETCH_MAX', 0.15))
order_f = np.argsort(pid, kind='stable')
bounds = np.r_[0, np.cumsum(faces)]
stretch = np.array([stretch_share(order_f[bounds[p]:bounds[p + 1]]) for p in range(npc)])
redo = np.flatnonzero(stretch > STRETCH_MAX) if os.environ.get('LM_REPACK_REUNWRAP') == '1' else np.array([], int)
stretched_report = {int(p): round(float(stretch[p]), 3) for p in np.flatnonzero(stretch > STRETCH_MAX)}
# Re-unwrapping here is off: it now happens once per model in furn_lm.prepare_model
# (model cache); the atlas only scales / offsets each placement's UV2.
if len(redo):
    import bmesh
    sys.path.insert(0, '/mnt/c/Users/archi/.kiro/crew/scratch')
    import auto_chart
    uvl = me.uv_layers['SimpleBake']
    for p in redo:
        sel = np.sort(order_f[bounds[p]:bounds[p + 1]])
        bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
        keep = np.zeros(nf, bool); keep[sel] = True
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if not keep[f.index]], context='FACES')
        m2 = bpy.data.meshes.new('redo'); bm.to_mesh(m2); bm.free()
        o2 = bpy.data.objects.new('redo', m2); bpy.context.scene.collection.objects.link(o2)
        m2.uv_layers.active = m2.uv_layers['SimpleBake']
        side_est = float(np.sqrt(max(surf[p], faces[p] * MIN_TEXELS / PX_PER_CM ** 2)) * PX_PER_CM)
        auto_chart.unwrap(o2, 'SimpleBake', min(TILE - 16, side_est), margin_px=2)
        nu = np.empty(len(m2.loops) * 2, np.float32); m2.uv_layers['SimpleBake'].data.foreach_get('uv', nu)
        loops = np.concatenate([np.arange(ls[f], ls[f] + lt[f]) for f in sel])
        un[loops] = np.clip(nu.reshape(-1, 2), 0, 1)
        bpy.data.objects.remove(o2); bpy.data.meshes.remove(m2)
    # refresh the per-face UV areas / fills of the re-unwrapped pieces
    cr = (un[li, 0] - un[first, 0]) * (un[nxt, 1] - un[first, 1]) - (un[nxt, 0] - un[first, 0]) * (un[li, 1] - un[first, 1])
    fuv = np.abs(np.add.reduceat(cr, ls)) * 0.5
    fill = np.bincount(pid, fuv, npc)
stretch_after = {int(p): round(stretch_share(order_f[bounds[p]:bounds[p + 1]]), 3) for p in redo}
need = faces * MIN_TEXELS / PX_PER_CM ** 2
side0 = np.sqrt(np.maximum(surf / np.maximum(fill, .02), need)) * PX_PER_CM
# UV islands: faces joined across an edge whose two UV ends match (rounded)
q = np.round(un * 2 ** 20).astype(np.int64)
kv = (lp.astype(np.int64) << 44) ^ (q[:, 0] << 22) ^ q[:, 1]
_, vk = np.unique(kv, return_inverse=True); vk = vk.ravel()
a, b = vk[li], vk[nxt]
ek = np.minimum(a, b).astype(np.int64) * (vk.max() + 1) + np.maximum(a, b)
lf = np.repeat(np.arange(nf), lt)
o = np.argsort(ek, kind='stable'); ks = ek[o]; fs = lf[o]
same = np.flatnonzero(ks[1:] == ks[:-1])
e1, e2 = fs[same], fs[same + 1]
lab = np.arange(nf)
for _ in range(64):
    while True:
        nl = lab[lab]
        if (nl == lab).all():
            break
        lab = nl
    la, lb = lab[e1], lab[e2]
    d = la != lb
    if not d.any():
        break
    lab[np.maximum(la[d], lb[d])] = np.minimum(la[d], lb[d])
_, isl = np.unique(lab, return_inverse=True); isl = isl.ravel(); ni = int(isl.max()) + 1
il = np.repeat(isl, lt)
ilo = np.full((ni, 2), np.inf); ihi = np.full((ni, 2), -np.inf)
np.minimum.at(ilo, il, un); np.maximum.at(ihi, il, un)
short = (ihi - ilo).min(1)                                     # island short side (0-1 of the block)
isurf = np.bincount(isl, cm2, ni)
ipiece = np.zeros(ni, np.int64); ipiece[isl] = pid
boost = np.ones(npc)
thin_px = np.zeros(npc)
for p in range(npc):
    s = ipiece == p
    if not s.any():
        continue
    o2 = np.argsort(short[s]); w = np.cumsum(isurf[s][o2]); w /= max(w[-1], 1e-9)
    e10 = short[s][o2][min(np.searchsorted(w, 0.10), len(o2) - 1)]
    thin_px[p] = e10 * side0[p]
    if thin_px[p] > 0:
        boost[p] = min(MAX_BOOST, max(1.0, MIN_ISLAND_PX / thin_px[p]))
density = 1.0
while True:
    sides = np.clip(side0 * boost * density, 16, TILE - 2 * GAP).astype(int)
    order = np.argsort(-sides, kind='stable')
    shelves, place = [], {}
    for i in order:
        s_ = int(sides[i])
        spot = next((sh for sh in shelves if sh[2] >= s_ and sh[3] + s_ + GAP <= TILE), None)
        if spot is None:
            tops = {}
            for sh in shelves:
                tops[sh[0]] = max(tops.get(sh[0], GAP), sh[1] + sh[2] + GAP)
            t = next((t for t in sorted(tops) if tops[t] + s_ + GAP <= TILE), None)
            if t is None:
                t = len(tops); tops[t] = GAP
            spot = [t, tops[t], s_, GAP]; shelves.append(spot)
        place[i] = (spot[0], spot[3], spot[1], s_)
        spot[3] += s_ + GAP
    ntile = 1 + max(p[0] for p in place.values())
    if ntile <= MAX_TILES:
        break
    density *= 0.9
pl = np.array([place[p] for p in range(npc)], np.float64)            # tile, x, y, side (px)
t_, x_, y_, s_ = pl[lp, 0], pl[lp, 1], pl[lp, 2], pl[lp, 3]
new = np.empty_like(un, dtype=np.float64)
new[:, 0] = un[:, 0] * s_ / TILE + t_ % 10 + x_ / TILE
new[:, 1] = un[:, 1] * s_ / TILE + t_ // 10 + y_ / TILE
me.uv_layers['SimpleBake'].data.foreach_set('uv', new.astype(np.float32).ravel())
me.update()
bpy.ops.wm.save_as_mainfile(filepath=dst, copy=False)
used = float((sides.astype(float) ** 2).sum())
print('REPACK', json.dumps({'pieces': npc, 'islands': ni, 'tiles': int(ntile), 'tile_px': TILE, 'density_scale': round(density, 3),
      'boosted_pieces': int((boost > 1.01).sum()), 'boost_max': round(float(boost.max()), 2),
      'thin_px_p10_before': round(float(np.percentile(thin_px, 10)), 2),
      'block_fill_of_tiles': round(used / (ntile * TILE * TILE), 3), 'sec': round(time.perf_counter() - t0, 1),
      'stretched_reunwrapped': {int(p): [round(float(stretch[p]), 3), stretch_after[int(p)], int(faces[p])] for p in redo},
      'stretched_left_as_is': stretched_report,
      'stretch_p154': round(float(stretch[154]), 3) if npc > 154 else None}), flush=True)
