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
import gc, json, math, os, resource, sys, time
import bpy
import numpy as np


def mem(stage):
    """Peak memory so far, so the log shows where it climbs (a 20M-face office passed 19 GB here)."""
    print('REPACK_MEM', stage, f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.1f}GB',
          f'{time.perf_counter() - t0:.0f}s', flush=True)


src, dst = sys.argv[sys.argv.index('--') + 1:]
TILE = int(os.environ.get('LM_TILE', 4096))
PX_PER_CM = float(os.environ.get('LM_PX_PER_CM', 1.0))
MIN_TEXELS = float(os.environ.get('LM_MIN_TEXELS_PER_FACE', 4))
MIN_ISLAND_PX = float(os.environ.get('LM_MIN_ISLAND_PX', 6))
MAX_BOOST = float(os.environ.get('LM_MAX_BOOST', 4))
MAX_TILES = int(os.environ.get('LM_MAX_TILES', 8))
MIN_SIDE = int(os.environ.get('LM_MIN_SIDE_PX', 16))   # smallest block; scale with LM_PX_PER_CM like LM_MIN_ISLAND_PX
GAP = 8
UNIT_CM = 10.0
# Memory: per-loop arrays are the cost (20M faces = 60M loops: one float64 pair is 1 GB). Loop indices are int32,
# temporaries are freed as soon as they are used, and the old SimpleBake UV is not read at all (the atlas is built
# from UV2_Model only). The numbers are the same as before: the UV math still runs in float64.
t0 = time.perf_counter()
bpy.ops.wm.open_mainfile(filepath=src)
mem('open')
obj = bpy.data.objects['Furniture_High']; me = obj.data; nf = len(me.polygons); n_loops = len(me.loops)
if 'UV2_Model' not in me.uv_layers:
    raise SystemExit('REPACK error: no UV2_Model layer (unwrap blend without the model cache)')
pid = np.empty(nf, np.int32); me.attributes['lm_piece'].data.foreach_get('value', pid)
ls = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', ls)
lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
area = np.empty(nf, np.float32); me.polygons.foreach_get('area', area); cm2 = area * UNIT_CM * UNIT_CM
lp = np.repeat(pid, lt)                                       # piece per loop
npc = int(pid.max()) + 1
# the model's own UV2 (model cache): the atlas is built from it, never from the
# previous atlas, and UV2 itself is not edited here
mu = np.empty(n_loops * 2, np.float32); me.uv_layers['UV2_Model'].data.foreach_get('uv', mu)
un = mu.reshape(-1, 2)                                        # float32 view; float64 only where the math needs it
# UV area per face (normalised) via fan triangles, in float64 as before
li = np.arange(n_loops, dtype=np.int32); first = np.repeat(ls, lt); nxt = li + 1
end = np.repeat(ls + lt, lt); wrap = nxt == end; nxt[wrap] = first[wrap]; del end, wrap
fuv = np.empty(nf)
CH = 1 << 22                                                  # faces per chunk
for f0 in range(0, nf, CH):
    f1 = min(nf, f0 + CH)
    l0, l1 = int(ls[f0]), int(ls[f1 - 1] + lt[f1 - 1])
    u = un[l0:l1].astype(np.float64); a_ = first[l0:l1] - l0; n_ = nxt[l0:l1] - l0
    cr = (u[:, 0] - u[a_, 0]) * (u[n_, 1] - u[a_, 1]) - (u[n_, 0] - u[a_, 0]) * (u[:, 1] - u[a_, 1])
    fuv[f0:f1] = np.abs(np.add.reduceat(cr, ls[f0:f1] - l0)) * 0.5
del u, a_, n_, cr, first
mem('face uv area')
fill = np.bincount(pid, fuv, npc)
surf = np.bincount(pid, cm2, npc)
faces = np.bincount(pid, minlength=npc)


def stretch_share(sel_faces):
    """Surface share whose UV density is under 1/5 of the piece's (area-weighted) median:
    a reused UV that squeezes big faces into slivers (wardrobe doors: 1.2 m2 triangles on a
    few texels next to the dark interior) bakes black streaks.
    A piece id without faces (ids are not always contiguous; prod 2026-11-30, a 2,045-item office)
    has nothing to stretch: 0, instead of indexing an empty array (IndexError)."""
    if len(sel_faces) == 0:
        return 0.0
    d = fuv[sel_faces] / np.maximum(cm2[sel_faces], 1e-9)
    w = cm2[sel_faces]
    o = np.argsort(d); c = np.cumsum(w[o]) / max(w.sum(), 1e-9)
    med = d[o][min(np.searchsorted(c, 0.5), len(o) - 1)]
    return float(w[d < 0.2 * med].sum() / max(w.sum(), 1e-9))


STRETCH_MAX = float(os.environ.get('LM_STRETCH_MAX', 0.15))
order_f = np.argsort(pid, kind='stable')
bounds = np.r_[0, np.cumsum(faces)]
stretch = np.array([stretch_share(order_f[bounds[p]:bounds[p + 1]]) for p in range(npc)])
stretched_report = {int(p): round(float(stretch[p]), 3) for p in np.flatnonzero(stretch > STRETCH_MAX)}
# UV2 is never re-unwrapped here: that happens once per model in furn_lm.prepare_model
# (model cache); the atlas only scales / offsets each placement's UV2. The old
# LM_REPACK_REUNWRAP=1 path was removed so it cannot be switched on by an inherited env.
if os.environ.get('LM_REPACK_REUNWRAP', '0') != '0':
    raise SystemExit('REPACK error: LM_REPACK_REUNWRAP is no longer supported (UV2 is fixed per model)')
need = faces * MIN_TEXELS / PX_PER_CM ** 2
side0 = np.sqrt(np.maximum(surf / np.maximum(fill, .02), need)) * PX_PER_CM
# UV islands: faces joined across an edge whose two UV ends match (rounded)
kv = lp.astype(np.int64) << 44
for c in (0, 1):
    q = np.round(un[:, c].astype(np.float64) * 2 ** 20).astype(np.int64)
    kv ^= q << 22 if c == 0 else q
del q
_, vk = np.unique(kv, return_inverse=True); vk = vk.ravel().astype(np.int32); del kv, _
nvk = int(vk.max()) + 1
a, b = vk[li], vk[nxt]; del vk, li, nxt
ek = np.minimum(a, b).astype(np.int64) * nvk + np.maximum(a, b); del a, b
mem('island edges')
o = np.argsort(ek, kind='stable'); ks = ek[o]; del ek
lf = np.repeat(np.arange(nf, dtype=np.int32), lt)
fs = lf[o]; del lf, o
same = np.flatnonzero(ks[1:] == ks[:-1]); del ks
e1, e2 = fs[same], fs[same + 1]; del fs, same
gc.collect()
mem('island pairs')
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
for c in (0, 1):
    u = un[:, c].astype(np.float64)
    np.minimum.at(ilo[:, c], il, u); np.maximum.at(ihi[:, c], il, u)
del il, u
short = (ihi - ilo).min(1)                                     # island short side (0-1 of the block)
isurf = np.bincount(isl, cm2, ni)
ipiece = np.zeros(ni, np.int64); ipiece[isl] = pid
boost = np.ones(npc)
thin_px = np.zeros(npc)
# islands grouped by piece once (was a scan of every island per piece: pieces x islands)
by_piece = np.argsort(ipiece, kind='stable')
cut = np.searchsorted(ipiece[by_piece], np.arange(npc + 1))
for p in range(npc):
    s = by_piece[cut[p]:cut[p + 1]]
    if not len(s):
        continue
    o2 = np.argsort(short[s]); w = np.cumsum(isurf[s][o2]); w /= max(w[-1], 1e-9)
    e10 = short[s][o2][min(np.searchsorted(w, 0.10), len(o2) - 1)]
    thin_px[p] = e10 * side0[p]
    if thin_px[p] > 0:
        boost[p] = min(MAX_BOOST, max(1.0, MIN_ISLAND_PX / thin_px[p]))
# Each piece's block is the box of its UV2 (side x UV2 extent), not the whole side x side square: a UV2
# packed into the unit square leaves strips free (long parts: pipes, rails). Square blocks held the BDCG
# atlas at 29 % texel fill, so its 24-tile cap scaled every island to 0.729 (2026-12-03).
# The atlas stays UV2_Model x side / TILE + offset per piece (furn_inst instancing, guard below).
blo = np.full((npc, 2), np.inf); bhi = np.full((npc, 2), -np.inf)
for c in (0, 1):
    u = un[:, c].astype(np.float64)
    np.minimum.at(blo[:, c], lp, u); np.maximum.at(bhi[:, c], lp, u)
del u
empty = ~np.isfinite(blo[:, 0])
blo[empty] = 0.0; bhi[empty] = 1.0                                     # piece ids without faces: as before
ext = bhi - blo                                                        # UV2 extent per piece (0-1)
mem('uv2 boxes')


def pack(density):
    """Shelf pack of the pieces' UV2 boxes at this density: tallest first, a box goes on the first shelf
    that is tall enough and has room, else on a new shelf in the first tile with room."""
    sides = np.clip(side0 * boost * density, MIN_SIDE,
                    (TILE - 2 * GAP) / np.maximum(ext.max(1), 1e-6)).astype(int)
    bw = np.maximum(1, np.ceil(ext[:, 0] * sides)).astype(int)
    bh = np.maximum(1, np.ceil(ext[:, 1] * sides)).astype(int)
    shelves, place = [], {}
    for i in np.lexsort((-bw, -bh)):
        w_, h_ = int(bw[i]), int(bh[i])
        spot = next((sh for sh in shelves if sh[2] >= h_ and sh[3] + w_ + GAP <= TILE), None)
        if spot is None:
            tops = {}
            for sh in shelves:
                tops[sh[0]] = max(tops.get(sh[0], GAP), sh[1] + sh[2] + GAP)
            t = next((t for t in sorted(tops) if tops[t] + h_ + GAP <= TILE), None)
            if t is None:
                t = len(tops); tops[t] = GAP
            spot = [t, tops[t], h_, GAP]; shelves.append(spot)
        place[i] = (spot[0], spot[3], spot[1], int(sides[i]))
        spot[3] += w_ + GAP
    return 1 + max(p[0] for p in place.values()), place, sides, bw, bh


# Largest density (up to 1) whose pack fits MAX_TILES: 0.9 steps down as before, then a bisection between
# the last step that fitted and the one that did not (the 0.9 steps alone left up to 10 % of the size unused).
density = 1.0
packed = pack(density)
if packed[0] > MAX_TILES:
    too_big = density
    while packed[0] > MAX_TILES:
        too_big = density
        density *= 0.9
        packed = pack(density)
    for _ in range(6):
        trial = pack((density + too_big) / 2)
        if trial[0] <= MAX_TILES:
            density, packed = (density + too_big) / 2, trial
        else:
            too_big = (density + too_big) / 2
ntile, place, sides, bw, bh = packed
pl = np.array([place[p] for p in range(npc)], np.float64)            # tile, x, y, side (px)
# per piece: scale and offset; per loop only through the piece id (no per-loop float64 copies of them).
# The block's corner is the UV2 box corner (blo): the offset moves UV2 by -blo x side.
S_, T10, T1 = pl[:, 3], pl[:, 0] % 10, pl[:, 0] // 10
X_, Y_ = (pl[:, 1] - blo[:, 0] * S_) / TILE, (pl[:, 2] - blo[:, 1] * S_) / TILE
sc, ox_, oy_ = S_ / TILE, T10 + X_, T1 + Y_
new = np.empty(n_loops * 2, np.float32)
for l0 in range(0, n_loops, CH * 3):
    l1 = min(n_loops, l0 + CH * 3); p_ = lp[l0:l1]; u = un[l0:l1].astype(np.float64)
    new[2 * l0:2 * l1:2] = u[:, 0] * S_[p_] / TILE + T10[p_] + X_[p_]
    new[2 * l0 + 1:2 * l1:2] = u[:, 1] * S_[p_] / TILE + T1[p_] + Y_[p_]
me.uv_layers['SimpleBake'].data.foreach_set('uv', new)
del new
me.update()
mem('atlas written')
# guard: the atlas UV read back is UV2_Model x (side / TILE) + offset per piece, and
# UV2_Model itself is unchanged (no island moved, scaled on its own or re-unwrapped)
chk = np.empty(n_loops * 2, np.float32); me.uv_layers['SimpleBake'].data.foreach_get('uv', chk)
affine_err = 0.0
for l0 in range(0, n_loops, CH * 3):
    l1 = min(n_loops, l0 + CH * 3); p_ = lp[l0:l1]
    c_ = chk[2 * l0:2 * l1].reshape(-1, 2).astype(np.float64)
    bx = (c_[:, 0] - ox_[p_]) / sc[p_]; by = (c_[:, 1] - oy_[p_]) / sc[p_]
    m_ = mu[2 * l0:2 * l1].reshape(-1, 2)
    affine_err = max(affine_err, float(np.abs(bx - m_[:, 0]).max(initial=0)), float(np.abs(by - m_[:, 1]).max(initial=0)))
del chk
mu2 = np.empty(n_loops * 2, np.float32); me.uv_layers['UV2_Model'].data.foreach_get('uv', mu2)
uv2_changed = bool((mu2 != mu).any()); del mu2
if uv2_changed or affine_err > 1e-3:
    raise SystemExit(f'REPACK error: atlas is not a scale/offset of UV2_Model (max err {affine_err}, uv2 changed {uv2_changed})')
mem('checked')
bpy.ops.wm.save_as_mainfile(filepath=dst, copy=False)
mem('saved')
used = float((bw.astype(float) * bh).sum())
print('REPACK', json.dumps({'pieces': npc, 'islands': ni, 'tiles': int(ntile), 'tile_px': TILE, 'density_scale': round(density, 3),
      'box_vs_square': round(used / max(float((sides.astype(float) ** 2).sum()), 1.0), 3),
      'boosted_pieces': int((boost > 1.01).sum()), 'boost_max': round(float(boost.max()), 2),
      'thin_px_p10_before': round(float(np.percentile(thin_px, 10)), 2),
      'block_fill_of_tiles': round(used / (ntile * TILE * TILE), 3), 'sec': round(time.perf_counter() - t0, 1),
      'stretched_left_as_is': stretched_report, 'atlas_affine_max_err_uv2': round(affine_err, 7),
      'stretch_p154': round(float(stretch[154]), 3) if npc > 154 else None}), flush=True)
