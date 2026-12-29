"""pipeline/xatlas_uv.py: UV from geometry alone, inside 0-1, no overlap, even texel density (skipped without xatlas)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
pytest.importorskip('xatlas')
import xatlas_uv  # noqa: E402


def _cube():
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.float32)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tri = [t for q in quads for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]
    tri = np.array(tri)
    return v[tri.reshape(-1)], tri.reshape(-1), np.arange(len(tri) * 3).reshape(-1, 3)


def test_rechart_cube_inside_unit_square_even_density():
    pos, vid, corner_tri = _cube()
    vid = np.array([tuple(p) for p in pos]).dot([1, 2, 4]).astype(np.int64)
    uv, info = xatlas_uv.rechart(pos, vid, corner_tri, 256)
    assert info['dropped'] == 0
    assert uv.min() >= 0.0 and uv.max() <= 1.0
    p5, p95 = xatlas_uv.density_spread(pos, uv, corner_tri)
    assert 0.9 < p5 <= p95 < 1.1
    assert xatlas_uv.tri_area(uv, corner_tri).sum() > 0.3
