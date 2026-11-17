"""Space lightmap UV onto ONE 4096 tile (pack only, no re-unwrap).

The 8 old 1024 tiles (u 0-8, row 0) become 8 blocks of a 3 x 3 grid in tile 1001,
each 1365 px instead of 1024 (1.78x texels), with an 8 px gap between blocks so the
bake margin of one block cannot run into the next.
Run: blender -b --python space_repack.py -- <in.blend> <out.blend>
"""
import sys
import bpy
import numpy as np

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
bpy.ops.wm.save_as_mainfile(filepath=dst, copy=False)
