"""GLIM 패커로 공간 UV 를 가로로 이어 붙인 여러 장(UDIM 1001, 1002, ...)에 패킹한다. bpy 가 필요 없다(numpy + ctypes).

UVPackmaster 의 `pack.tiles`(타일 격자 N x 1) 대신 쓴다(LM_SPACE_PACKER=glim). 방법: 폭 N*tile_px, 높이 tile_px 인
한 캔버스에 GLIM 패커로 섬을 넣는다. 패커는 모든 섬에 같은 배율을 곱해 캔버스에 가장 크게 들어가는 배율을 이분 탐색하므로,
UVPackmaster 가 N 장에 맞추는 것과 같은 문제다. 섬이 타일 경계에 걸치지 않도록 라이브러리가 타일마다 경계 열을 막는다
(uvpacker_set_tile_width). 결과 UV 의 u 는 0..N(타일 번호가 정수부), v 는 0..1.
"""
import ctypes
import os

import numpy as np

GLIM_PACK_LIB = os.environ.get('EB_GLIM_PACK_LIB', '/opt/glim/lib/libglim_pack.so')
_lib = {}


def _glim_lib(path=None):
    path = path or GLIM_PACK_LIB
    if path not in _lib:
        lib = ctypes.CDLL(path)
        u32, f32, b, vp = ctypes.c_uint32, ctypes.c_float, ctypes.c_bool, ctypes.c_void_p
        lib.uvpacker_create.restype = vp
        lib.uvpacker_create.argtypes = [u32, u32, u32, b, b, b, f32]
        lib.uvpacker_set_options.argtypes = [vp, b, u32]
        lib.uvpacker_set_tile_width.argtypes = [vp, u32, u32]
        lib.uvpacker_add_mesh.argtypes = [vp, vp, u32, vp, u32, vp, u32, f32, u32]
        lib.uvpacker_pack.restype = b
        lib.uvpacker_pack.argtypes = [vp]
        lib.uvpacker_get_mesh_uvs.restype = b
        lib.uvpacker_get_mesh_uvs.argtypes = [vp, u32, vp, u32]
        lib.uvpacker_get_coverage.restype = f32
        lib.uvpacker_get_coverage.argtypes = [vp]
        lib.uvpacker_destroy.argtypes = [vp]
        _lib[path] = lib
    return _lib[path]


def pack_tiles(pos, uv, tri, tile_count, tile_px=1024, gap_px=12, edge_px=8, lib_path=None, iterations=12):
    """Pack the islands of one mesh into tile_count tiles side by side.

    pos (n, 3) and uv (n, 2): one entry per corner (loop); tri (m, 3): corner indices of the triangles to pack
    (a subset of the mesh is fine). gap_px: gap between two islands in texels of a tile_px tile (the packer pads every island by half of it);
    iterations: bisection steps on the scale. 12 packs in half the time of 25 at the same fill (300 islands: 2.9 s vs 5.3 s, coverage 0.9422 vs 0.9423; 8 starts to lose fill).
    edge_px: least distance of an island to the tile's border. Returns (uv_out (n, 2), info). Corners of no triangle keep their UV.
    """
    if min(int(tile_count), int(tile_px)) < 1 or min(int(gap_px), int(edge_px)) < 0 or int(iterations) < 1:
        raise ValueError(f'invalid packer settings: tile_count={tile_count} tile_px={tile_px} gap_px={gap_px} edge_px={edge_px} iterations={iterations}')
    lib = _glim_lib(lib_path)
    n = len(uv)
    tri = np.ascontiguousarray(np.asarray(tri, np.uint32).reshape(-1))
    pos = np.ascontiguousarray(pos, np.float32)
    uv = np.ascontiguousarray(uv, np.float32)
    margin = (int(gap_px) + 1) // 2
    inset = max(0, int(edge_px) - margin)   # texels kept free at a tile edge besides the island margin
    h = lib.uvpacker_create(int(tile_px) * int(tile_count), int(tile_px), iterations, True, True, True, 0.0)
    try:
        lib.uvpacker_set_options(h, True, margin)
        lib.uvpacker_set_tile_width(h, int(tile_px), inset)
        lib.uvpacker_add_mesh(h, pos.ctypes.data, n, uv.ctypes.data, n, tri.ctypes.data, len(tri), 1.0, 0)
        if not lib.uvpacker_pack(h):
            raise RuntimeError('GLIM packer found no layout')
        out = np.zeros_like(uv)
        if not lib.uvpacker_get_mesh_uvs(h, 0, out.ctypes.data, n):
            raise RuntimeError('GLIM packer returned no UVs')
        coverage = float(lib.uvpacker_get_coverage(h))
    finally:
        lib.uvpacker_destroy(h)
    used = np.zeros(n, bool)
    used[tri] = True
    out[~used] = uv[~used]
    out[used, 0] *= tile_count          # the canvas was tile_count tiles wide: 0..1 -> 0..tile_count
    return out, {'coverage': coverage, 'tile_count': int(tile_count), 'tile_px': int(tile_px), 'gap_px': int(gap_px), 'edge_px': int(edge_px)}


def tri_area(uv, tri):
    a, b, c = uv[tri[:, 0]], uv[tri[:, 1]], uv[tri[:, 2]]
    return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))


def islands(pos, uv, tri):
    """Island id per triangle: triangles joined by a corner with the same position and UV (as the packer splits them)."""
    key = np.round(np.concatenate([pos, uv], 1) * 1e4).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1)
    parent = np.arange(vid.max() + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for t in tri:
        r = find(vid[t[0]])
        for k in (1, 2):
            s = find(vid[t[k]])
            if s != r:
                parent[s] = r
    roots = np.array([find(vid[t[0]]) for t in tri])
    return np.unique(roots, return_inverse=True)[1]


def _raster(uv, tri, ids, size=1024, tiles=1):
    """Label image (size, tiles * size) of the islands, conservative: every pixel a triangle touches."""
    img = np.zeros((size, size * tiles), np.int32)
    over = 0
    for k, t in enumerate(tri):
        p = uv[t] * size
        lo = np.floor(p.min(0)).astype(int)
        hi = np.ceil(p.max(0)).astype(int)
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, [size * tiles, size])
        if (hi <= lo).any():
            continue
        xs, ys = np.meshgrid(np.arange(lo[0], hi[0]) + .5, np.arange(lo[1], hi[1]) + .5)
        a, b, c = p
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        w1 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / d
        w2 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / d
        w3 = 1 - w1 - w2
        e = 0.75 / max(np.hypot(*(b - a)), 1.0)   # about a pixel of slack: conservative coverage
        m = (w1 >= -e) & (w2 >= -e) & (w3 >= -e)
        sub = img[lo[1]:hi[1], lo[0]:hi[0]]
        lab = ids[k] + 1
        sub[m & (sub == 0)] = lab
        over += int((m & (sub != 0) & (sub != lab)).sum())
    return img, over


def _pair(img, dx, dy):
    """Two views of img whose pixels are (dx, dy) apart."""
    h, w = img.shape
    a = img[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    b = img[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    return a, b


def _least_gap(img, limit):
    """Smallest Chebyshev distance (texels) between two different islands of a label image, or limit when none is closer."""
    for g in range(1, limit):
        for dx in range(-g, g + 1):
            for dy in range(-g, g + 1):
                if max(abs(dx), abs(dy)) != g or (dy, dx) <= (0, 0):
                    continue
                a, b = _pair(img, dx, dy)
                if ((a != 0) & (b != 0) & (a != b)).any():
                    return g - 1
    return limit


def layout_metrics(uv, tri, ids, tile_px=1024, max_gap=40):
    """Quality numbers of a layout in 1001, 1002, ...: tiles used, per tile fill, island overlap pixels,
    out-of-tile corners, least gap between islands (texels, Chebyshev, up to max_gap)."""
    tri = np.asarray(tri)
    c = uv[tri].mean(1)
    tile_of = np.floor(c[:, 0]).astype(int)
    area = tri_area(uv, tri)
    tiles = sorted(set(tile_of.tolist()))
    fill = {int(t): float(area[tile_of == t].sum()) for t in tiles}
    # corners inside their own tile
    lo = np.floor(c[:, 0]).astype(int)[:, None]
    ux = uv[tri][:, :, 0]
    outside = int(((ux < lo - 1e-6) | (ux > lo + 1 + 1e-6) | (uv[tri][:, :, 1] < -1e-6) | (uv[tri][:, :, 1] > 1 + 1e-6)).sum())
    # raster per tile
    overlap = 0
    gap = max_gap
    for t in tiles:
        sel = np.where(tile_of == t)[0]
        u2 = uv[tri[sel]].copy()
        u2[:, :, 0] -= t
        img, over = _raster(u2.reshape(-1, 2), np.arange(len(sel) * 3).reshape(-1, 3), ids[sel], tile_px)
        overlap += over
        gap = min(gap, _least_gap(img, gap))
    return {'tiles': tiles, 'fill_by_tile': fill, 'overlap_px': overlap, 'outside_corners': outside, 'min_gap_px': gap}
