"""pipeline/glim_build.py: 메시 캐시(CacheWriter -> read_cache)를 거쳐도 Builder 가 직접 처리한 것과 출력이 바이트 단위로 같다. Blender 없이 돈다."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))

import glim_build  # noqa: E402

ARGS = dict(res=64, res_prefix='S=32,F=64', group_tag='Space=S,Furn=F', white_gain=0.962, group_opts='{"denoise":true}')


def quad_mesh(name, src, uv_off, sheet=False, flip=False, luv=True):
    """사각형 2개(루프 8개, 삼각형 4개). 앞 사각형은 재질 슬롯 0, 뒤 사각형은 슬롯 1"""
    co = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0], [3, 1, 0], [2, 1, 0]], np.float32)
    lvi = np.arange(8, dtype=np.int32)
    nrm = np.tile(np.array([[0, 0, 1]], np.float32), (8, 1))
    tri = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], np.int32)
    base = np.array([[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]], np.float32)
    uv = np.concatenate([base + uv_off, base + (0.5, 0.0) + uv_off]).astype(np.float32) if luv else None
    mat = np.eye(4)
    mat[:3, 3] = (1, 2, 3)
    if flip:
        mat[0, 0] = -1
    mal = [dict(intensity=0.5, tex=0, uv='', xf=None, wrap=True, sheet=False), None]
    mem = [None, dict(rgb=np.array([2.0, 1.0, 0.5]), tex=None, uv='', xf=None, wrap=True)]
    rng = np.random.default_rng(3)
    layer = rng.random((8, 2)).astype(np.float32)
    return dict(name=name, src_name=src, matrix=mat, co=co.reshape(-1), lvi=lvi, nrm=nrm, tri=tri, tmat=np.array([0, 0, 1, 1], np.int32),
                uv=uv, sheet_sel=np.array([True, True, False, False]) if sheet else None, mal=mal, mem=mem, me_names=['a', 'b'],
                loop_uv=lambda n: layer)


def instances():
    return [quad_mesh('Space_Lightmap', 'Space_Lightmap', (0, 0)),
            quad_mesh('Furn_A', 'Furn_A', (1, 0), sheet=True),
            quad_mesh('Furn_B', 'Furn_B', (0, 1), flip=True),
            quad_mesh('Caster', 'Caster', (0, 0), luv=False)]


def run(out, via_cache):
    out.mkdir()
    if via_cache:
        w = glim_build.CacheWriter(str(out / 'cache'), ARGS)
        for d in instances():
            w.add(d)
        w.finish({}, [])
        idx, items = glim_build.read_cache(str(out / 'cache'))
        b = glim_build.Builder(idx['args'], str(out), alpha_tex=list(idx['alpha_tex']))
        for d in items:
            b.add_instance(d)
    else:
        b = glim_build.Builder(ARGS, str(out), alpha_tex=[])
        for d in instances():
            b.add_instance(d)
    groups, meshes = b.write()
    return groups, meshes, b.stats


def test_cache_roundtrip_same_output(tmp_path):
    g1, m1, s1 = run(tmp_path / 'direct', False)
    g2, m2, s2 = run(tmp_path / 'cached', True)
    assert (g1, m1, s1) == (g2, m2, s2)
    assert (tmp_path / 'direct' / 'meshes.bin').read_bytes() == (tmp_path / 'cached' / 'meshes.bin').read_bytes()
    for g in g1:
        if 'emission' in g:
            assert (tmp_path / 'direct' / g['emission']).read_bytes() == (tmp_path / 'cached' / g['emission']).read_bytes()
    # 기대하는 구조: 공간(S)·가구(F) 그룹, 양면 시트 뒷면은 타일 +30, 캐스터 그룹
    names = [g['name'] for g in g1]
    assert {'S1001', 'F1002', 'F1032', 'F1011', 'casters'} <= set(names)
    assert s1['sheet_flip_triangles'] == 2 and s1['casters_only'] == 1 and s1['objects'] == 3


def test_sheet_alpha_png_matches_blender_order(tmp_path):
    """시트 알파: PNG 첫 채널을 알파 그림(0행이 위)로 쓴다. Blender pixels(아래 행이 앞)와 같은 순서로 읽어 [::-1] 하면 PNG 와 같아야 한다"""
    from PIL import Image
    px = np.arange(12 * 8, dtype=np.uint8).reshape(8, 12) * 2
    Image.fromarray(np.stack([px, px, px], -1)).save(tmp_path / 'sheet.1001.png')
    b = glim_build.Builder(dict(ARGS, alpha_sheet=str(tmp_path / 'sheet.{tile}.png')), str(tmp_path), alpha_tex=[])
    assert b.sheet_alpha(1001) == 0 and b.sheet_alpha(1031) == 0          # 뒷면(+30)은 같은 시트
    got = np.fromfile(tmp_path / 'alpha_0.r8', np.uint8).reshape(8, 12)
    assert (got == px).all()
    assert b.alpha_tex[0]['w'] == 12 and b.alpha_tex[0]['h'] == 8
    assert b.sheet_alpha(1002) == -1                                       # 시트 파일 없음
