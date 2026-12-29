"""Lightmap clean-up shared by space_post.py and furn_web.py (runs inside Blender).

coverage(): which texels each UDIM tile's triangles really cover (no bake margin), by
  sampling every triangle densely enough (< 1 texel spacing). Islands are packed with
  an empty gap, so a filter limited to covered texels can never cross a UV seam into
  another island or another piece.
despeckle(): lone texels far from their covered 3x3 median take the median level.
blur(): masked 3x3 mean repeated N times, covered texels only (edge of an island only
  averages with its own island).
"""
import math

import bpy
import numpy as np


def coverage(obj_name, blend, uv_name, size):
    """{udim tile: bool[h*w]} for the object's UV map (object appended, then removed).
    Cached next to the blend (UVs change only on unwrap; ~20 s for 3.8M faces)."""
    import os
    from pathlib import Path
    blend = Path(blend)
    cache = blend.with_name(f'{blend.stem}.cov_{obj_name}_{size[0]}.npz')
    if cache.exists() and cache.stat().st_mtime >= blend.stat().st_mtime:
        d = np.load(cache)
        return {int(k): np.unpackbits(d[k])[:size[0] * size[1]].astype(bool) for k in d.files}
    masks = _coverage(obj_name, blend, uv_name, size)
    np.savez_compressed(cache, **{str(t): np.packbits(m) for t, m in masks.items()})
    os.utime(cache)
    return masks


def _coverage(obj_name, blend, uv_name, size):
    with bpy.data.libraries.load(str(blend), link=False) as (src, dst):
        dst.objects = [obj_name]
    obj = dst.objects[0]
    me = obj.data
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    tri = np.empty(n * 3, np.int32)
    me.loop_triangles.foreach_get('loops', tri)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[uv_name].data.foreach_get('uv', uv)
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(me)
    w, h = size
    p = uv.reshape(-1, 2)[tri.reshape(-1, 3)]                 # (n, 3, 2)
    base = np.floor(p.mean(1))                                  # tile of the centroid
    tile = (1001 + base[:, 0] + 10 * base[:, 1]).astype(np.int64)
    px = (p - base[:, None, :]) * np.array([w, h], np.float32)
    edge = np.max(np.linalg.norm(px - np.roll(px, 1, 1), axis=2), 1)
    steps = np.clip(np.ceil(edge * 1.2), 1, 4096).astype(np.int64)
    masks = {int(t): np.zeros(w * h, bool) for t in np.unique(tile)}

    def mark(sel, k):
        a, b, c = px[sel, 0], px[sel, 1], px[sel, 2]
        ii, jj = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing='ij')
        keep = ii + jj <= k
        u, v = (ii[keep] / k)[None, :, None], (jj[keep] / k)[None, :, None]
        pts = a[:, None] * (1 - u - v) + b[:, None] * u + c[:, None] * v
        pts = np.concatenate([pts, ((a + b + c) / 3)[:, None]], 1)
        x = np.clip(pts[..., 0].astype(np.int64), 0, w - 1)
        y = np.clip(pts[..., 1].astype(np.int64), 0, h - 1)
        tt = np.repeat(tile[sel], x.shape[1])
        flat = (y * w + x).ravel()
        for t in np.unique(tt):
            masks[int(t)][flat[tt == t]] = True

    for k in np.unique(steps):
        sel = np.flatnonzero(steps == k)
        chunk = max(1, 2_000_000 // ((k + 1) * (k + 2) // 2 + 1))
        for i in range(0, len(sel), chunk):
            mark(sel[i:i + chunk], int(k))
    return masks


def box3(v, m, w, h):
    """3x3 mean over covered texels only."""
    v = v.reshape(h, w, -1)
    mm = m.reshape(h, w, 1).astype(np.float32)
    acc = np.zeros_like(v)
    cnt = np.zeros_like(mm)
    vm = v * mm
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            acc += np.roll(vm, (dy, dx), (0, 1))
            cnt += np.roll(mm, (dy, dx), (0, 1))
    return (acc / np.maximum(cnt, 1e-6)).reshape(-1, v.shape[-1])


def despeckle(v, m, size, rel=0.45):
    w, h = size
    v = v.reshape(len(m), -1).copy()
    lum = np.where(m, v.mean(1), np.nan).reshape(h, w)
    stack = np.stack([np.roll(lum, (dy, dx), (0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    with np.errstate(all='ignore'):
        med = np.nan_to_num(np.nanmedian(stack, 0)).reshape(-1)
    nb = box3(v, m, w, h)
    l = v.mean(1)
    bad = m & ((l < rel * med) | (l > med / rel)) & (med > 1e-3)
    v[bad] = nb[bad] * (med[bad] / np.maximum(nb[bad].mean(1), 1e-6))[:, None]
    return v, int(bad.sum())


def blur(v, m, size, passes):
    w, h = size
    v = v.reshape(len(m), -1).copy()
    for _ in range(passes):
        v = np.where(m[:, None], box3(v, m, w, h), v)
    return v


def clean(v, m, size, passes, rel=0.45):
    """despeckle + masked blur; v (N, C) or (N,), m = covered texels."""
    flat = v.ndim == 1
    v2, nbad = despeckle(v[:, None] if flat else v, m, size, rel)
    v2 = blur(v2, m, size, passes)
    return (v2[:, 0] if flat else v2), nbad


def fill(values, covered, size, iterations=24):
    """Push covered texels into empty neighbours (4-neighbour average, repeated)."""
    w, h = size
    v = values.reshape(h, w, -1).copy()
    m = covered.reshape(h, w).copy()
    for _ in range(iterations):
        if m.all():
            break
        acc = np.zeros_like(v)
        cnt = np.zeros((h, w, 1), np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            acc += np.roll(v, (dy, dx), (0, 1)) * np.roll(m, (dy, dx), (0, 1))[..., None]
            cnt += np.roll(m, (dy, dx), (0, 1))[..., None]
        grow = (~m) & (cnt[..., 0] > 0)
        v[grow] = acc[grow] / cnt[grow]
        m |= grow
    return v.reshape(values.shape)


import json as _json
from pathlib import Path as _Path

SHADE = _json.loads((_Path(__file__).with_name('shade_params.json')).read_text())


def shade_factor(light, shadow, ao, weight):
    """Viewer merge() (multiply light, multiply shadow, multiply AO) as ONE factor per
    texel with the values in shade_params.json. light (N,3) normalised (0.5 = room
    median), shadow / ao (N,), weight (N,) = 0 on glass (no shadow / AO there).
    Returns sqrt(F / scale) in 0-1 (sqrt keeps precision in the shadows on 8 bit)."""
    p = SHADE
    lum = light.mean(1, keepdims=True)
    lc = np.clip(lum + (light - lum) * p['light_sat'], 0, 1)
    f = np.maximum(1 - p['light_mix'] + p['light_mix'] * 2 * lc, 0)          # mix(base, base*2lc, k)
    s = np.power(np.clip(shadow, 0, 1), p['shadow_str'])
    f = f * (1 - p['shadow_mix'] * weight + p['shadow_mix'] * weight * s)[:, None]
    a = np.power(np.clip(ao, 0, 1), p['ao_str'])
    f = f * (1 - p['ao_mix'] * weight + p['ao_mix'] * weight * a)[:, None]
    return np.sqrt(np.clip(f / p['scale'], 0, 1))
