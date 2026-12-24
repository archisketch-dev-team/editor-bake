"""pipeline/glim_raster.py: 발광 삼각형 그리기의 빠른 구현이 예전 구현(삼각형마다 반복)과 바이트 단위로 같다."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))

import glim_raster  # noqa: E402


def scene(seed, n, res, tex_hw=None, wrap=True, preset=False):
    rng = np.random.default_rng(seed)
    # 작은 삼각형, 큰 삼각형, 겹침, 거의 퇴화한 삼각형이 섞이게
    c = rng.random((n, 1, 2)) * 1.2 - 0.1
    sz = rng.choice([0.002, 0.01, 0.05, 0.4], size=(n, 1, 1))
    uv = (c + rng.normal(size=(n, 3, 2)) * sz).reshape(-1, 2) + (3.0, 1.0)      # 타일 (3,1)
    uv[:6] = np.repeat([[3.5, 1.5]], 6, 0)                                       # 퇴화(한 점)
    tri = np.arange(n * 3).reshape(n, 3)
    rng.shuffle(tri)
    uvt = rng.random((n * 3, 2)) * 1.5
    tex = None if tex_hw is None else rng.random((*tex_hw, 3)).astype(np.float32)
    if tex is not None:
        tex[::3, ::2] = 0                  # 검은 텍셀(비어 있다고 보는 값)도 섞는다
    em = dict(rgb=np.array([1.5, 0.5, 0.25]) if tex is None else np.full(3, 2.0), tex=tex, wrap=wrap)
    out = np.zeros((res, res, 3), np.float32)
    if preset:
        out[::5, ::7] = 0.3
    return out, uv, tri, uvt, em, tex


@pytest.mark.parametrize('tex_hw,wrap,preset', [(None, True, False), (None, True, True), ((37, 53), True, False), ((64, 64), False, True)])
@pytest.mark.parametrize('seed', [1, 2, 3])
def test_fast_equals_ref(seed, tex_hw, wrap, preset):
    res = 96
    out, uv, tri, uvt, em, tex = scene(seed, 3000, res, tex_hw, wrap, preset)
    ref = out.copy()
    glim_raster.raster_emission_ref(ref, uv - (3.0, 1.0), tri, uvt, em, tex)
    fast = out.copy()
    glim_raster.CHUNK_PX, old = 5000, glim_raster.CHUNK_PX         # 여러 덩어리로 나뉘는 경우도 확인
    try:
        glim_raster.raster_emission_fast(fast, uv, (3.0, 1.0), tri, uvt, em, tex)
    finally:
        glim_raster.CHUNK_PX = old
    assert ref.max() > 0
    assert ref.tobytes() == fast.tobytes()


def test_empty_and_degenerate_only():
    out = np.zeros((8, 8, 3), np.float32)
    uv = np.full((3, 2), 0.5)
    glim_raster.raster_emission_fast(out, uv, (0.0, 0.0), np.array([[0, 1, 2]]), None, dict(rgb=np.ones(3), tex=None, wrap=True), None)
    glim_raster.raster_emission_fast(out, uv, (0.0, 0.0), np.zeros((0, 3), int), None, dict(rgb=np.ones(3), tex=None, wrap=True), None)
    assert not out.any()


@pytest.mark.parametrize('tex_hw', [None, (37, 53)])
def test_big_triangle_is_split_into_bands_and_equals_ref(tex_hw):
    """경계 상자가 상한(CHUNK_PX)보다 큰 삼각형 하나: 행 띠로 나뉘어도 예전 구현과 같고, 한 번에 만드는 쌍 수는 상한을 넘지 않는다
    (독립 검수 NB-REVIEW: 2048 시트 전체를 덮는 삼각형 하나가 상한을 4배 넘겼다)."""
    res = 160
    rng = np.random.default_rng(7)
    uv = np.array([(0, 0), (1, 0), (0, 1), (0.1, 0.1), (0.9, 0.2), (0.3, 0.95)], float) + (3.0, 1.0)   # 시트 전체를 덮는 삼각형 + 겹치는 삼각형
    tri = np.array([[0, 1, 2], [3, 4, 5]])
    uvt = rng.random((6, 2)) * 1.5
    tex = None if tex_hw is None else rng.random((*tex_hw, 3)).astype(np.float32)
    em = dict(rgb=np.array([1.5, 0.5, 0.25]) if tex is None else np.full(3, 2.0), tex=tex, wrap=True)
    ref = np.zeros((res, res, 3), np.float32)
    glim_raster.raster_emission_ref(ref, uv - (3.0, 1.0), tri, uvt, em, tex)
    sizes = []
    real = glim_raster._apply_in_order
    glim_raster._apply_in_order = lambda out3, key, inside, col: (sizes.append(len(key)), real(out3, key, inside, col))[1]
    glim_raster.CHUNK_PX, old = 2000, glim_raster.CHUNK_PX
    try:
        fast = np.zeros((res, res, 3), np.float32)
        glim_raster.raster_emission_fast(fast, uv, (3.0, 1.0), tri, uvt, em, tex)
    finally:
        glim_raster.CHUNK_PX = old
        glim_raster._apply_in_order = real
    assert ref.max() > 0
    assert ref.tobytes() == fast.tobytes()
    assert len(sizes) > 10 and max(sizes) <= 2000          # 25600 텍셀 경계 상자가 2000 이하 덩어리로 나뉘었다
