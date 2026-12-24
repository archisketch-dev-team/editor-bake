"""Space lightmap UV onto ONE 4096 tile (pack only, no re-unwrap).

The 8 old 1024 tiles (u 0-8, row 0) become 8 blocks of a 3 x 3 grid in tile 1001,
each 1365 px instead of 1024 (1.78x texels), with an 8 px gap between blocks so the
bake margin of one block cannot run into the next.
Run: blender -b --python space_repack.py -- <in.blend> <out.blend>

SPACE_PACK=udim (off by default): after the grid step every UV island is scaled by SPACE_TEXEL_SCALE
(one factor for all islands: texel density stays equal on every surface) and shelf-packed over as many
4096 UDIM tiles as needed (1001, 1002, ... 10 per row), SPACE_PACK_GAP_PX apart. Islands keep their shape
(scale + offset only, no re-unwrap, no rotation). 2026-11-18: wall blotches came from too few texels per
wall (8192 test: narrow-wall noise 0.135 -> 0.091 at 128 spp); one 4096 tile cannot hold more (island
packing inside one tile: 1.04x).
SPACE_UV_CACHE=<file.npz>: the first run saves grid UV + packed UV per loop; later runs (the furniture
prebake has the same space mesh) apply it, so both blends and space.glb (pipeline/space_glb_udim.py) agree.
"""
import os
import sys
import bpy
import numpy as np


def udim_pack(o):
    me = o.data
    lay = me.uv_layers['SimpleBake']
    uv = np.empty(len(me.loops) * 2, np.float32); lay.data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    cache = os.environ.get('SPACE_UV_CACHE', '')
    if cache and os.path.exists(cache):
        z = np.load(cache)
        if len(z['grid']) != len(uv) or np.abs(z['grid'] - uv).max() > 1e-5:
            raise RuntimeError(f'SPACE_UV_CACHE {cache} was made for another space mesh')
        lay.data.foreach_set('uv', z['new'].astype(np.float32).ravel()); me.update()
        print('SPACE_PACK udim from cache', cache, 'tiles', sorted(set(z['tiles'].tolist())), flush=True)
        return
    k = float(os.environ.get('SPACE_TEXEL_SCALE', '2.2'))
    gap = float(os.environ.get('SPACE_PACK_GAP_PX', '16')) / TILE_PX
    nl = len(me.loops)
    lv = np.empty(nl, np.int64); me.loops.foreach_get('vertex_index', lv)
    ls = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get('loop_total', lt)
    face_of = np.repeat(np.arange(len(ls)), lt)
    # islands: faces joined where a mesh vertex has the same UV on both faces
    key = {}
    par = np.arange(len(ls))
    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]; i = par[i]
        return i
    for l in range(nl):
        kk = (int(lv[l]), round(float(uv[l, 0]), 6), round(float(uv[l, 1]), 6))
        f = face_of[l]
        if kk in key:
            a, b = find(f), find(key[kk])
            if a != b:
                par[a] = b
        else:
            key[kk] = f
    isl_f = np.array([find(f) for f in range(len(ls))]); isl = isl_f[face_of]
    ids = np.unique(isl)
    lo = {i: uv[isl == i].min(0) for i in ids}; hi = {i: uv[isl == i].max(0) for i in ids}
    size = {i: (hi[i] - lo[i]) * k for i in ids}
    if max(max(s) for s in size.values()) + 2 * gap > 1:
        raise RuntimeError('an island scaled by SPACE_TEXEL_SCALE does not fit one tile')
    order = sorted(ids, key=lambda i: -size[i][1])
    place, tile, x, y, row_h = {}, 0, gap, gap, 0.0
    for i in order:                                    # shelf pack: rows of decreasing height
        w, h = size[i]
        if x + w + gap > 1:
            x, y, row_h = gap, y + row_h + gap, 0.0
        if y + h + gap > 1:
            tile, x, y, row_h = tile + 1, gap, gap, 0.0
        place[i] = (tile, x, y); x += w + gap; row_h = max(row_h, h)
    new = np.empty_like(uv)
    tiles = np.empty(nl, np.int64)
    for i in ids:
        m = isl == i; t, px, py = place[i]
        new[m] = (uv[m] - lo[i]) * k + [px + t % 10, py + t // 10]
        tiles[m] = 1001 + t
    lay.data.foreach_set('uv', new.astype(np.float32).ravel()); me.update()
    if cache:
        np.savez(cache, grid=uv, new=new, tiles=tiles)
    area = sum(float(size[i][0] * size[i][1]) for i in ids)
    print('SPACE_PACK udim', o.name, 'islands', len(ids), 'texel scale', k, 'tiles', tile + 1,
          'island bbox fill of tiles', round(area / (tile + 1), 3), flush=True)

src, dst = sys.argv[sys.argv.index('--') + 1:]
bpy.ops.wm.open_mainfile(filepath=src)
GRID, TILE_PX, GAP_PX = 3, 4096, 8
cell = 1.0 / GRID
scale = cell - GAP_PX / TILE_PX
for o in bpy.data.objects:
    if o.type != 'MESH' or not o.name.startswith('Space_Lightmap') or 'SimpleBake' not in o.data.uv_layers:
        continue
    me = o.data
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers['SimpleBake'].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    ls = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get('loop_total', lt)
    k = np.floor(np.add.reduceat(uv[:, 0], ls) / lt).astype(int)          # old tile per face (row 0)
    if (np.floor(np.add.reduceat(uv[:, 1], ls) / lt) != 0).any() or k.max() >= GRID * GRID:
        raise RuntimeError('unexpected space UV layout')
    kl = np.repeat(k, lt)
    local = uv - np.stack([kl, np.zeros_like(kl)], 1)
    off = np.stack([(kl % GRID) * cell, (kl // GRID) * cell], 1) + (cell - scale) / 2
    me.uv_layers['SimpleBake'].data.foreach_set('uv', (local * scale + off).astype(np.float32).ravel())
    me.update()
    print('SPACE_REPACK', o.name, 'old tiles', sorted(set(k.tolist())), '-> 1001, block px', round(scale * TILE_PX), flush=True)
    if os.environ.get('SPACE_PACK', 'grid') == 'udim':
        udim_pack(o)
bpy.ops.wm.save_as_mainfile(filepath=dst, copy=False)
