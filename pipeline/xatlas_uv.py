"""xatlas(UV 펴기+패킹을 한 번에 하는 C++ 라이브러리, MIT)로 가구 한 조각의 UV2 를 다시 만든다. bpy 가 필요 없다(numpy + xatlas).

LM_UV_PACKER=xatlas 에서만 쓴다. 기존 경로(자동 차트 + GLIM 패커)가 만든 UV2 의 채움률이 낮을 때(큰 섬 몇 개가
정사각형을 못 채우는 경우) 형상만으로 차트를 새로 나눠 같은 정사각형에 더 큰 배율로 넣는다. 더 나아지지 않으면 호출한 쪽이 기존 UV 를 그대로 둔다.
xatlas 는 파이썬 모듈이다: pip install xatlas (Blender 의 파이썬이면 --target 으로 설치하고 EB_XATLAS_PATH 에 그 폴더를 적는다).
"""
import os
import sys

import numpy as np

if os.environ.get('EB_XATLAS_PATH') and os.environ['EB_XATLAS_PATH'] not in sys.path:
    sys.path.insert(0, os.environ['EB_XATLAS_PATH'])


def tri_area(uv, tri):
    a, b, c = uv[tri[:, 0]], uv[tri[:, 1]], uv[tri[:, 2]]
    return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))


def rechart(pos, vidx, tri, tex_px, gap_px=2, edge_px=1):
    """New UVs in 0-1 for the triangles `tri` (corner indices) from their geometry alone.

    pos (n, 3) and vidx (n,): position and vertex id of every corner (loop). Returns (uv (n, 2) float32, info).
    One xatlas call with texels_per_unit=0 (xatlas picks the largest scale that fits one atlas); a second atlas
    means a retry at 0.9 of its estimate. Triangles xatlas drops (slivers under ~0.1 texel2) are put on their
    neighbours' average so no corner lands outside 0-1; info['dropped'] counts them. Raises when xatlas is missing.
    """
    import xatlas
    tex_px, gap_px, edge_px = int(tex_px), int(gap_px), int(edge_px)
    res = max(16, tex_px - 2 * edge_px)
    tri = np.asarray(tri, np.int64)
    verts, inv = np.unique(np.asarray(vidx)[tri.reshape(-1)], return_inverse=True)
    pts = np.zeros((len(verts), 3), np.float32)
    pts[inv] = np.asarray(pos, np.float32)[tri.reshape(-1)]
    idx = np.ascontiguousarray(inv.reshape(-1, 3), np.uint32)
    tpu = 0.0
    for tries in range(1, 9):
        atlas = xatlas.Atlas()
        atlas.add_mesh(pts, idx)
        po = xatlas.PackOptions()
        po.resolution = res
        po.padding = gap_px
        po.texels_per_unit = tpu
        po.rotate_charts = True
        po.max_chart_size = 0
        atlas.generate(pack_options=po)
        if atlas.atlas_count == 1:
            break
        tpu = (tpu or atlas.texels_per_unit) * 0.9
    else:
        raise RuntimeError('xatlas needs more than one atlas')
    _, out_idx, out_uv = atlas.get_mesh(0)
    atlas_of, _ = atlas.get_mesh_vertex_assignment(0)
    flat = out_idx.reshape(-1)
    uv = out_uv[flat].astype(np.float64) * (res / tex_px) + edge_px / tex_px
    bad = (atlas_of[flat] != 0).reshape(-1, 3).any(1)
    out = np.zeros((len(pos), 2), np.float32)
    out[tri.reshape(-1)] = uv
    if bad.any():
        good = tri[~bad].reshape(-1)
        out[tri[bad].reshape(-1)] = out[good].mean(0) if len(good) else 0.5
    return out, {'charts': int(atlas.chart_count), 'dropped': int(bad.sum()), 'tries': tries, 'texels_per_unit': float(atlas.texels_per_unit)}


def density_spread(pos, uv, tri):
    """(p5, p95) of the texel density per triangle relative to the median (sqrt(uv area / surface area)), triangles with a tiny area left out."""
    a3 = 0.5 * np.linalg.norm(np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]]), axis=1)
    au = tri_area(uv, tri)
    keep = (a3 > a3.sum() * 1e-6) & (au > 0)
    if not keep.any():
        return 0.0, 0.0
    d = np.sqrt(au[keep] / a3[keep])
    m = np.median(d)
    return float(np.percentile(d, 5) / m), float(np.percentile(d, 95) / m)
