import importlib
import sys
from pathlib import Path

import numpy as np

PIPELINE = Path(__file__).resolve().parents[1] / 'pipeline'


def load_island_rim(monkeypatch):
    # Blender's bundled Python has no scipy, so island_rim has to import without it.
    monkeypatch.setitem(sys.modules, 'scipy', None)
    monkeypatch.setitem(sys.modules, 'scipy.ndimage', None)
    monkeypatch.syspath_prepend(str(PIPELINE))
    sys.modules.pop('island_rim', None)
    return importlib.import_module('island_rim')


def test_imports_without_scipy(monkeypatch):
    load_island_rim(monkeypatch)


def test_deep_inside_matches_taxicab_distance(monkeypatch):
    rim = load_island_rim(monkeypatch)
    rng = np.random.default_rng(3)
    inside = np.zeros((60, 70), dtype=bool)
    inside[1:-1, 1:-1] = rng.random((58, 68)) > .02
    inside[5:40, 8:50] = True
    ys, xs = np.nonzero(~inside)
    outside = np.stack([ys, xs], axis=1)
    for texels in (1, 4, 9):
        expected = np.zeros_like(inside)
        for y, x in zip(*np.nonzero(inside)):
            expected[y, x] = np.abs(outside - (y, x)).sum(axis=1).min() >= texels
        assert np.array_equal(rim.deep_inside(inside, texels), expected)


def test_repairs_bright_rim_and_keeps_interior(monkeypatch):
    rim = load_island_rim(monkeypatch)
    ids = np.full((60, 60), -1, dtype=np.int32)
    ids[10:50, 10:50] = 0
    rgb = np.full((60, 60, 3), .2, dtype=np.float32)
    rgb[10:13, 10:50] = 2.0
    repaired = rim.repair_bright_rims(rgb, ids)
    assert repaired > 0
    # The repair spreads at most 24 texels from the island core, so corner texels stay as they were.
    assert np.allclose(rgb[10:13, 25:35], .2)
    assert np.allclose(rgb[30:40, 20:40], .2)


def test_small_island_without_core_is_untouched(monkeypatch):
    rim = load_island_rim(monkeypatch)
    ids = np.full((40, 40), -1, dtype=np.int32)
    ids[10:30, 10:30] = 0
    rgb = np.full((40, 40, 3), 1.0, dtype=np.float32)
    rgb[10, 10:30] = 5.0
    assert rim.repair_bright_rims(rgb, ids) == 0
