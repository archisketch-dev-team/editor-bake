"""pipeline/glim_tile_pack.py: GLIM packer over several UDIM tiles side by side (LM_SPACE_PACKER=glim).

Needs libglim_pack.so: EB_GLIM_PACK_LIB, else engines/glim/pack/target/release (cargo build --release there), else skipped.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'pipeline'))
LIB = os.environ.get('EB_GLIM_PACK_LIB') or str(ROOT / 'engines/glim/pack/target/release/libglim_pack.so')
pytestmark = pytest.mark.skipif(not os.path.exists(LIB), reason='libglim_pack.so is not built')

import glim_tile_pack as gp  # noqa: E402


def make_islands(count, seed=1):
    """count flat islands (triangle pairs of a rectangle, random size) with UVs at world scale, all overlapping at the origin."""
    rng = np.random.default_rng(seed)
    pos, uv, tri = [], [], []
    for i in range(count):
        w, h = rng.uniform(.05, .6, 2)
        base = len(uv)
        c = [(0, 0), (w, 0), (w, h), (0, h)]
        uv += c
        pos += [(x * 3, y * 3, i) for x, y in c]
        tri += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    return np.array(pos, np.float32), np.array(uv, np.float32), np.array(tri)


@pytest.mark.parametrize('tiles', [1, 3, 5])
def test_islands_stay_in_one_tile_without_overlap(tiles):
    pos, uv, tri = make_islands(40)
    out, info = gp.pack_tiles(pos, uv, tri, tiles, 256, 12, 8, lib_path=LIB)
    ids = gp.islands(pos, uv, tri)
    m = gp.layout_metrics(out, tri, ids, 256)
    assert m['overlap_px'] == 0
    assert m['outside_corners'] == 0
    assert max(m['tiles']) < tiles
    # an island is never split between two tiles
    for i in np.unique(ids):
        u = out[tri[ids == i]][:, :, 0]
        assert np.floor(u.min() + 1e-6) == np.floor(u.max() - 1e-6)


def test_gap_and_edge_distance():
    pos, uv, tri = make_islands(30, seed=2)
    out, _ = gp.pack_tiles(pos, uv, tri, 3, 512, 12, 8, lib_path=LIB)
    m = gp.layout_metrics(out, tri, gp.islands(pos, uv, tri), 512)
    assert m['min_gap_px'] >= 12
    corners = out[tri].reshape(-1, 2)
    f = corners[:, 0] - np.floor(corners[:, 0] - 1e-9)
    edge = min(f.min(), (1 - f).min(), corners[:, 1].min(), (1 - corners[:, 1]).min()) * 512
    assert edge >= 8 - 1e-3


def test_relative_scale_is_kept_and_fills_the_tiles():
    pos, uv, tri = make_islands(40, seed=3)
    out, _ = gp.pack_tiles(pos, uv, tri, 2, 512, 12, 8, lib_path=LIB)
    ids = gp.islands(pos, uv, tri)
    ratio = np.array([gp.tri_area(out, tri[ids == i]).sum() / gp.tri_area(uv, tri[ids == i]).sum() for i in np.unique(ids)])
    assert ratio.max() / ratio.min() < 1.01         # one scale for all islands
    assert gp.tri_area(out, tri).sum() > .45 * 2    # fills at least 45 % of the 2 tiles (random rectangles, 90 degree turns only)


def test_more_tiles_do_not_shrink_the_islands():
    pos, uv, tri = make_islands(40, seed=4)
    a = []
    for tiles in (1, 2, 4):
        out, _ = gp.pack_tiles(pos, uv, tri, tiles, 256, 12, 8, lib_path=LIB)
        a.append(gp.tri_area(out, tri).sum())
    assert a[0] < a[1] < a[2]


def test_subset_of_triangles_leaves_other_corners_alone():
    pos, uv, tri = make_islands(10, seed=5)
    keep = tri[:10]
    out, _ = gp.pack_tiles(pos, uv, keep, 2, 256, 12, 8, lib_path=LIB)
    unused = np.setdiff1d(np.arange(len(uv)), keep.reshape(-1))
    assert np.array_equal(out[unused], uv[unused])


def test_sliver_triangle_stays_inside_its_tile():
    """독립 검수 NB-REVIEW: 가느다란 삼각형(폭 1e-6)이 UDIM 경계를 넘어 옆 타일에 놓였다. 분리축을 정규화하지 않아 점유 픽셀이 사라졌다."""
    uv = np.array([(0, 0), (1, 0), (0, 1e-6), (0, 0), (.5, 0), (0, .5)], np.float32)
    pos = np.array([(x, y, z) for (x, y), z in zip(uv, [0, 0, 0, 1, 1, 1])], np.float32)
    tri = np.array([[0, 1, 2], [3, 4, 5]])
    for tiles in (1, 3, 5):
        out, _ = gp.pack_tiles(pos, uv, tri, tiles, 1024, 12, 8, lib_path=LIB)
        edge = 8 / 1024
        for t in (out[:3], out[3:]):
            assert len(set(np.floor(t[:, 0]).astype(int))) == 1                       # 한 삼각형의 꼭짓점이 모두 같은 타일
            f = t[:, 0] % 1
            assert (f >= edge - 1e-3).all() and (f <= 1 - edge + 1e-3).all()           # 타일 가장자리 안쪽
            assert (t[:, 1] >= edge - 1e-3).all() and (t[:, 1] <= 1 - edge + 1e-3).all()


def test_invalid_settings_are_refused():
    pos, uv, tri = make_islands(3)
    for kw in ({'gap_px': -1}, {'edge_px': -2}, {'iterations': 0}):
        with pytest.raises(ValueError):
            gp.pack_tiles(pos, uv, tri, 2, 256, **{'gap_px': 12, 'edge_px': 8, **kw}, lib_path=LIB)
    with pytest.raises(ValueError):
        gp.pack_tiles(pos, uv, tri, 0, 256, 12, 8, lib_path=LIB)
