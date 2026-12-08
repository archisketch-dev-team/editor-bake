"""pipeline/glim_raster.py: glim_export.py 의 발광 삼각형 -> 라이트맵 텍셀 그리기.

raster_emission_ref  : 예전 구현(삼각형마다 파이썬 반복). 결과의 기준이고 EB_GLIM_EXPORT_FAST=0 일 때 쓴다.
raster_emission_fast : 같은 계산을 삼각형 여러 개씩 한꺼번에 한다. 텍셀 하나에 여러 삼각형이 닿을 때의 "나중에 그린 것이 이긴다"
                       규칙(바깥 텍셀은 비어 있을 때만 칠함)까지 삼각형 순서 그대로 지켜서 결과가 바이트 단위로 같다.
numpy 만 쓴다(Blender 없이 시험 가능).
"""
import numpy as np

NEAR_PX = 0.71              # 텍셀 반대각선: 이 안쪽 바깥 텍셀은 비어 있을 때만 칠한다
CHUNK_PX = 1 << 20          # 한 번에 만드는 (삼각형, 텍셀) 쌍 수의 대략 상한


def raster_emission_ref(out, luv, tri, uvt, em, tex):
    """발광 삼각형을 라이트맵 텍셀(0행이 위)에 그린다. 텍셀 중심이 삼각형 안이면 칠하고,
    0.71텍셀(텍셀 반대각선) 안쪽 바깥 텍셀은 비어 있을 때만 칠한다(GLIM 커버리지 가장자리 텍셀용).
    tex: 방출 그림 (h, w, 3) 또는 None(단색 em['rgb'])"""
    res = out.shape[0]
    P = np.stack([luv[:, 0] * res, (1.0 - luv[:, 1]) * res], -1)
    for t in tri:
        a, b, c = P[t]
        lo, hi = np.floor(np.minimum(np.minimum(a, b), c) - 1).astype(int), np.ceil(np.maximum(np.maximum(a, b), c) + 1).astype(int)
        x0, y0, x1, y1 = max(lo[0], 0), max(lo[1], 0), min(hi[0], res), min(hi[1], res)
        v0, v1 = b - a, c - a
        den = v0[0] * v1[1] - v0[1] * v1[0]
        if x1 <= x0 or y1 <= y0 or abs(den) < 1e-12:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        d = np.stack([xs.ravel() + 0.5 - a[0], ys.ravel() + 0.5 - a[1]], -1)
        l1 = (d[:, 0] * v1[1] - d[:, 1] * v1[0]) / den
        l2 = (v0[0] * d[:, 1] - v0[1] * d[:, 0]) / den
        L = np.stack([1 - l1 - l2, l1, l2], -1)
        dist = L * abs(den) / np.array([np.linalg.norm(c - b), np.linalg.norm(v1), np.linalg.norm(v0)])  # 각 변까지 거리(px)
        near = (dist >= -NEAR_PX).all(1)
        if not near.any():
            continue
        inside = (dist >= 0).all(1)
        Lc = np.clip(L[near], 0, None)
        Lc /= Lc.sum(1, keepdims=True)
        if tex is None:
            col = np.broadcast_to(em['rgb'], (len(Lc), 3))
        else:
            uv = Lc @ uvt[t]
            h, w = tex.shape[:2]
            tx, ty = uv[:, 0] * w, uv[:, 1] * h
            if em['wrap']:
                tx, ty = np.mod(np.floor(tx), w), np.mod(np.floor(ty), h)
            tx = np.clip(tx, 0, w - 1).astype(int)
            ty = np.clip(ty, 0, h - 1).astype(int)
            col = tex[ty, tx] * em['rgb']
        yy, xx = ys.ravel()[near], xs.ravel()[near]
        put = inside[near] | (out[yy, xx].max(1) <= 0)
        out[yy[put], xx[put]] = col[put]


def _norm2(x, y):
    """np.linalg.norm(길이 2 벡터)와 같은 값 (제곱합의 제곱근). 같다는 것은 tests/test_glim_raster.py 가 확인한다"""
    return np.sqrt(x * x + y * y)


def raster_emission_fast(out, uv, off, tri, uvt, em, tex):
    """raster_emission_ref 와 같은 결과. uv: 루프별 UV 전체(타일 오프셋 빼기 전), off: (u0, v0).
    uvt: 루프별 UV0 (텍스처 방출일 때만 쓰임)"""
    res = out.shape[0]
    tri = np.asarray(tri)
    n = len(tri)
    if n == 0:
        return
    Q = uv[tri] - off                                            # (n, 3, 2) 타일 안 UV
    P = np.stack([Q[..., 0] * res, (1.0 - Q[..., 1]) * res], -1)     # (n, 3, 2)
    a, b, c = P[:, 0], P[:, 1], P[:, 2]
    lo = np.floor(np.minimum(np.minimum(a, b), c) - 1).astype(int)
    hi = np.ceil(np.maximum(np.maximum(a, b), c) + 1).astype(int)
    x0, y0 = np.maximum(lo[:, 0], 0), np.maximum(lo[:, 1], 0)
    x1, y1 = np.minimum(hi[:, 0], res), np.minimum(hi[:, 1], res)
    v0, v1 = b - a, c - a
    den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    ok = ~((x1 <= x0) | (y1 <= y0) | (np.abs(den) < 1e-12))
    sel = np.flatnonzero(ok)
    if len(sel) == 0:
        return
    # 삼각형마다 세 변 길이(np.linalg.norm 과 같은 값)
    e = np.stack([c[sel] - b[sel], v1[sel], v0[sel]], 1)         # (k, 3, 2)
    nrm = np.stack([_norm2(e[:, j, 0], e[:, j, 1]) for j in range(3)], 1)    # (k, 3)
    w_, h_ = (x1 - x0)[sel], (y1 - y0)[sel]
    # 경계 상자가 상한(CHUNK_PX)보다 큰 삼각형은 행 띠로 나눈다. 한 삼각형 안에서 텍셀은 겹치지 않고 띠는 같은 자리에서
    # 순서대로 이어지므로 다른 삼각형과의 적용 순서(나중에 그린 것이 이긴다)와 결과는 그대로다. 나누지 않으면 큰 면 하나가
    # 한 번에 (경계 상자 텍셀 수)만큼 배열을 만든다(2048 시트 전체를 덮는 삼각형: 400만 쌍).
    rows = np.maximum(CHUNK_PX // np.maximum(w_, 1), 1)               # 한 띠의 행 수
    nb = -(-h_ // rows)                                               # 띠 수(올림)
    item = np.repeat(np.arange(len(sel)), nb)                         # 작업 조각 -> sel 안의 위치(순서 유지)
    band = np.arange(len(item)) - np.repeat(np.cumsum(nb) - nb, nb)   # 조각이 몇 번째 띠인지
    iy0 = y0[sel][item] + band * rows[item]
    iy1 = np.minimum(iy0 + rows[item], y1[sel][item])
    cnt = w_[item] * (iy1 - iy0)
    cum = np.cumsum(cnt)
    out3 = out.reshape(-1, 3)
    pos = 0
    k = len(item)
    while pos < k:
        base = cum[pos - 1] if pos else 0
        end = max(int(np.searchsorted(cum, base + CHUNK_PX, side='right')), pos + 1)
        end = min(end, k)
        s = slice(pos, end)
        it = item[s]                                              # sel 안의 위치
        ti = sel[it]                                              # 원래 삼각형 번호
        m = cnt[s]
        rep = np.repeat(np.arange(end - pos), m)
        local = np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m)
        ww = w_[it][rep]
        xs = x0[ti][rep] + local % ww
        ys = iy0[s][rep] + local // ww
        A = a[ti][rep]
        V0, V1 = v0[ti][rep], v1[ti][rep]
        DEN = den[ti][rep]
        d0 = xs + 0.5 - A[:, 0]
        d1 = ys + 0.5 - A[:, 1]
        l1 = (d0 * V1[:, 1] - d1 * V1[:, 0]) / DEN
        l2 = (V0[:, 0] * d1 - V0[:, 1] * d0) / DEN
        L = np.stack([1 - l1 - l2, l1, l2], -1)
        dist = L * np.abs(DEN)[:, None] / nrm[it][rep]
        near = (dist >= -NEAR_PX).all(1)
        if near.any():
            inside = (dist >= 0).all(1)[near]
            Lc = np.clip(L[near], 0, None)
            Lc /= Lc.sum(1, keepdims=True)
            rn = rep[near]
            if tex is None:
                col = np.broadcast_to(em['rgb'], (len(Lc), 3))
            else:
                uvk = _matmul_rows(Lc, uvt[tri[ti]][rn])
                h, w = tex.shape[:2]
                tx, ty = uvk[:, 0] * w, uvk[:, 1] * h
                if em['wrap']:
                    tx, ty = np.mod(np.floor(tx), w), np.mod(np.floor(ty), h)
                tx = np.clip(tx, 0, w - 1).astype(int)
                ty = np.clip(ty, 0, h - 1).astype(int)
                col = tex[ty, tx] * em['rgb']
            key = ys[near] * res + xs[near]
            _apply_in_order(out3, key, inside, col)
        pos = end


def _matmul_rows(Lc, M):
    """행마다 (1,3)@(3,2) — 예전 구현의 Lc @ uvt[t] 와 같은 곱셈 순서"""
    return np.matmul(Lc[:, None, :], M)[:, 0, :]


def _apply_in_order(out3, key, inside, col):
    """기록(key, inside, col)을 들어온 순서대로 적용: inside 면 항상 칠하고, 아니면 그 텍셀이 비어 있을 때(max<=0)만 칠한다.
    같은 텍셀의 기록은 차례(rank)별로 나눠 한 차례씩 한꺼번에 적용하므로 순서 의존 결과가 같다."""
    o = np.argsort(key, kind='stable')
    ks = key[o]
    first = np.r_[True, ks[1:] != ks[:-1]]
    gstart = np.maximum.accumulate(np.where(first, np.arange(len(ks)), 0))
    rank = np.arange(len(ks)) - gstart
    by_rank = np.argsort(rank, kind='stable')
    counts = np.bincount(rank)
    p = 0
    for cnt in counts:
        r = o[by_rank[p:p + cnt]]
        p += cnt
        kk = key[r]
        put = inside[r] | (out3[kk].max(1) <= 0)
        out3[kk[put]] = col[r][put]
