"""lm_repack.py packs each piece's UV2 box (not a square block): boxes must not overlap (GAP apart), stay inside
their tile, and the atlas stays UV2_Model x scale + offset per piece. Long pieces (UV2 using a strip of the
unit square) must cost less room than their square, so a capped atlas keeps larger islands.

Run: blender -b --factory-startup --python-exit-code 1 --python tests/blender_atlas_boxes.py
"""
import contextlib, io, json, os, sys, tempfile
from pathlib import Path

import bpy
import numpy as np

PIPE = Path(__file__).resolve().parents[1] / 'pipeline'


def build(path):
    """Pieces of n quads in a row: UV2 spans x 0-1, y 0-aspect (a long part such as a rail or a pipe)."""
    verts, faces, uv2, piece = [], [], [], []
    rng = np.random.default_rng(3)
    for p in range(40):
        n = int(rng.integers(2, 12)); length = float(rng.uniform(5, 40)); aspect = float(rng.choice([1.0, 0.5, 0.2, 0.08]))
        z = p * 3.0
        base = len(verts)
        for i in range(n + 1):
            x = length * i / n
            verts += [(x, 0.0, z), (x, length * aspect, z)]
        for i in range(n):
            a, b = base + 2 * i, base + 2 * i + 2
            faces.append((a, b, b + 1, a + 1))
            u0, u1 = i / n, (i + 1) / n
            uv2 += [(u0, 0.0), (u1, 0.0), (u1, aspect), (u0, aspect)]
            piece.append(p)
    me = bpy.data.meshes.new('Furniture_High')
    me.from_pydata(verts, [], faces)
    me.uv_layers.new(name='SimpleBake')
    lay = me.uv_layers.new(name='UV2_Model')
    lay.data.foreach_set('uv', np.asarray(uv2, np.float32).ravel())
    me.attributes.new('lm_piece', 'INT', 'FACE').data.foreach_set('value', np.asarray(piece, np.int32))
    obj = bpy.data.objects.new('Furniture_High', me)
    bpy.context.scene.collection.objects.link(obj)
    bpy.ops.wm.save_as_mainfile(filepath=path)


def repack(src, dst, max_tiles):
    os.environ.update(LM_TILE='512', LM_MAX_TILES=str(max_tiles), LM_PX_PER_CM='1.0', LM_MIN_SIDE_PX='16')
    sys.argv = [sys.argv[0], '--', src, dst]
    out = io.StringIO()
    path = str(PIPE / 'lm_repack.py')
    with contextlib.redirect_stdout(out):
        exec(compile(open(path).read(), path, 'exec'), {'__name__': '__main__', '__file__': path})
    line = next(l for l in out.getvalue().splitlines() if l.startswith('REPACK '))
    return json.loads(line[len('REPACK '):])


def boxes(path):
    bpy.ops.wm.open_mainfile(filepath=path)
    me = bpy.data.objects['Furniture_High'].data
    nl, nf = len(me.loops), len(me.polygons)
    a = np.empty(nl * 2, np.float32); me.uv_layers['SimpleBake'].data.foreach_get('uv', a); a = a.reshape(-1, 2)
    m = np.empty(nl * 2, np.float32); me.uv_layers['UV2_Model'].data.foreach_get('uv', m); m = m.reshape(-1, 2)
    pid = np.empty(nf, np.int32); me.attributes['lm_piece'].data.foreach_get('value', pid)
    lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
    lp = np.repeat(pid, lt)
    out = {}
    for p in np.unique(pid):
        s = lp == p
        lo, hi = a[s].min(0), a[s].max(0)
        tile = np.floor(lo).astype(int)
        assert (np.floor(hi - 1e-6).astype(int) == tile).all(), f'piece {p} crosses a tile edge'
        scale = (hi - lo) / np.maximum(m[s].max(0) - m[s].min(0), 1e-9)
        assert abs(scale[0] - scale[1]) < 1e-3 * scale.max(), f'piece {p}: atlas is not a uniform scale of UV2'
        out[int(p)] = (tuple(tile), (lo - tile) * 512, (hi - tile) * 512, float(scale[0]))
    return out


def main():
    tmp = tempfile.mkdtemp(prefix='atlas_boxes_')
    src, dst = os.path.join(tmp, 'in.blend'), os.path.join(tmp, 'out.blend')
    build(src)
    free = repack(src, dst, 99)
    b = boxes(dst)
    items = list(b.values())
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (ti, loi, hii, _), (tj, loj, hij, _) = items[i], items[j]
            if ti != tj:
                continue
            gap = np.maximum(loj - hii, loi - hij).max()
            assert gap >= 8 - 1.01, f'boxes overlap or closer than GAP: {gap:.2f} px'
    assert free['box_vs_square'] < 0.8, free
    # capped: the boxes need less room than squares, so the same cap keeps a larger density
    capped = repack(src, dst, max(1, free['tiles'] // 2))
    assert capped['tiles'] <= max(1, free['tiles'] // 2), capped
    assert capped['density_scale'] < 1.0, capped
    print('ATLAS_BOXES_OK', 'pieces', len(b), 'free', {k: free[k] for k in ('tiles', 'density_scale', 'box_vs_square')},
          'capped', {k: capped[k] for k in ('tiles', 'density_scale', 'box_vs_square')}, flush=True)


main()
