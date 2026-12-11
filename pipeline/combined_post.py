"""Combined bake post step: lit side per texel + fill of unwritten texels.

For every base tile t: a = <prefix>.t.exr (front), b = <prefix>.(t + 10*B_ROWS).exr (flipped
copy, if baked). The side with the brighter 3x3 mean (written texels only) is kept, as in
furn_web.py (a per-texel max flips between neighbours: salt and pepper). Texels never written
(alpha 0 in the bake; older bakes without coverage alpha: RGB 0) and written texels at exactly
0 (sample point buried in other geometry; sub-texel faces, faces closed on both sides, UV gaps) are
filled from their written neighbours (furn_web.fill, 4-neighbour average, repeated).
A/B switches LM_ZERO, LM_FILL_SRC, LM_EDGE_LEAK: see below (defaults = the behaviour above).
Run: blender -b --factory-startup --python combined_post.py -- <in_dir> <out_dir> <prefix> [b_rows]
 or without Blender, with the Python that ships in the Blender folder (numpy + OpenEXR; run_pipeline.sh default,
 EB_POST_BLENDER=1 = the Blender run above):
     <blender dir>/5.3/python/bin/python3.13 combined_post.py <in_dir> <out_dir> <prefix> [b_rows]
Only the EXR read / write (load, save) differ between the two; the maths is the same numpy code.
"""
import json, os, re, sys
import numpy as np
try:
    import bpy
except ImportError:          # plain Python: EXR through the OpenEXR module
    bpy = None
    import OpenEXR

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
src, dst, prefix = args[:3]
b_rows = int(args[3]) if len(args) > 3 else 3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texel_flood import grow_neighbours

os.makedirs(dst, exist_ok=True)


def box3(v, m, w, h):
    """3x3 mean over written texels only (lm_clean.box3)."""
    v = v.reshape(h, w, -1)
    mm = m.reshape(h, w, 1).astype(np.float32)
    acc = np.zeros_like(v); cnt = np.zeros_like(mm); vm = v * mm
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            acc += np.roll(vm, (dy, dx), (0, 1)); cnt += np.roll(mm, (dy, dx), (0, 1))
    return (acc / np.maximum(cnt, 1e-6)).reshape(-1, v.shape[-1])


BORDER_PX = int(os.environ.get('LM_FILL_BORDER_PX', 8))


def fill(values, known, w, h, iterations=64):
    """Push-pull fill: every unknown texel gets the average of the known texels of the
    smallest enclosing 2^k block (mip pyramid of known values, read back coarse to fine).
    Same result as the old 4-neighbour flood near islands, but O(N) and it reaches every
    texel (the 64-pass flood took ~40 s per 4096 tile and left 43 % of tile 1001 empty).
    Needs power-of-two sizes; other sizes fall back to the flood."""
    if (w & (w - 1)) or (h & (h - 1)) or w != h:
        return _fill_flood(values, known, w, h, iterations)
    # the first BORDER_PX texels around islands (what bilinear / mip reads) exactly as the
    # old flood; only the far gaps come from the pyramid
    values, known = _fill_flood(values, known, w, h, BORDER_PX, return_mask=True)
    c = values.shape[1]
    v = [values.reshape(h, w, c).astype(np.float32) * known.reshape(h, w, 1)]
    m = [known.reshape(h, w, 1).astype(np.float32)]
    while v[-1].shape[0] > 1:
        a, b = v[-1], m[-1]
        s = a.shape[0] // 2
        v.append(a.reshape(s, 2, s, 2, c).sum((1, 3)))
        m.append(b.reshape(s, 2, s, 2, 1).sum((1, 3)))
    avg = v[-1] / np.maximum(m[-1], 1e-9)
    for lv in range(len(v) - 2, -1, -1):
        up = np.repeat(np.repeat(avg, 2, 0), 2, 1)
        own = v[lv] / np.maximum(m[lv], 1e-9)
        avg = np.where(m[lv] > 0, own, up)
    return avg.reshape(values.shape)


def _fill_flood(values, known, w, h, iterations=64, return_mask=False):
    """furn_web.fill: push known texels into empty neighbours."""
    v = values.reshape(h, w, -1).copy(); m = known.reshape(h, w).copy()
    grow_neighbours(v, m, iterations)
    if return_mask:
        return v.reshape(values.shape), m.ravel()
    return v.reshape(values.shape)


# Each switch below is one A/B factor; the defaults are the behaviour before they were added.
# LM_ZERO: fill (default) = written texels at exactly 0 are filled like unwritten ones (see the loop);
# keep = the alpha coverage is used as is, a written 0 stays 0; classify = only zeros inside solid zero
# areas are filled (known_mask). lp1 64 spp space sheet: 21.5 % of the island texels are 0, 92 % of them in
# zero areas > 2000 texels (buried), but in dim light (neighbours 0.003-0.03) 32-38 % of the texels are
# scattered zeros of the 1-bounce light itself; filling those raised the dim areas 1.8x (15x15 means).
ZERO = os.environ.get('LM_ZERO', 'fill')
# LM_FILL_SRC: what the fill grows from. raw (default): the written texels as baked. smooth: their 5x5 mean
# over written texels, so the margin is not a streak of single noisy rim texels (OIDN reads those streaks as
# structure; lp1 space sheet, border band roughness after RTLightmap 0.082 -> 0.052).
FILL_SRC = os.environ.get('LM_FILL_SRC', 'raw')
# LM_EDGE_LEAK: rim texels (<= 1 texel from the unwritten area) darker than this x the written texels 3+
# texels further in are filled like unwritten ones (sample points touching other geometry). 0 (default) = off.
EDGE_LEAK = float(os.environ.get('LM_EDGE_LEAK', '0'))
LUM = np.array([.2126, .7152, .0722], np.float32)


def box(x, r):
    k = 2 * r + 1
    pad = [(r + 1, r), (r + 1, r)] + [(0, 0)] * (x.ndim - 2)
    c = np.cumsum(np.cumsum(np.pad(x, pad), 0, dtype=np.float64), 1)
    return ((c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)).astype(np.float32)


def masked_mean(v, m, r):
    mm = m.astype(np.float32)
    return box(v * mm[..., None], r) / np.maximum(box(mm, r), 1e-6)[..., None]


def drop_leaks(v, m):
    """written mask without the dark rim texels (EDGE_LEAK)"""
    deep, rim = m.copy(), np.zeros_like(m)
    for i in range(2):                                         # 8-neighbour erosion: deep = 3+ texels in
        e = deep.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                e &= np.roll(deep, (dy, dx), (0, 1))
        if i == 0:
            rim = m & ~e
        deep = e
    near_deep = box(deep.astype(np.float32), 3) > 0
    y_in = masked_mean(v, deep, 3) @ LUM
    y_rim = masked_mean(v, m, 1) @ LUM
    leak = rim & near_deep & (y_rim < EDGE_LEAK * y_in)
    return m & ~leak, int(leak.sum())


def known_mask(peak, cov, w, h):
    """texels the fill keeps (the rest is filled from them). LM_ZERO=fill: written and not 0. keep: written
    (alpha coverage as is). classify: written, except zeros inside a solid zero area (>= 96 % of the written
    texels of their 5x5 are 0, grown 2 texels through zeros): buried sample points; scattered zeros in dim light are kept."""
    if ZERO == 'keep':
        return cov.copy(), 0
    nzm = cov & (peak > 0)
    if ZERO == 'fill':
        return nzm, int((cov & ~nzm).sum())
    zr = (cov & ~nzm).reshape(h, w)
    # share of zeros among the written texels of the 5x5 (an island border does not make a buried area look scattered)
    share = box(zr.astype(np.float32), 2) / np.maximum(box(cov.reshape(h, w).astype(np.float32), 2), 1e-6)
    bur = zr & (share >= 0.96 - 1e-6)
    for _ in range(2):
        g = bur.copy()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            g |= np.roll(bur, (dy, dx), (0, 1))
        bur = zr & g
    return cov & ~bur.ravel(), int(bur.sum())


def _read_exr_rgba(p):
    """RGBA float32 rows (Blender's image.pixels order: bottom row first) of an EXR; alpha 1 when the file has none."""
    ch = OpenEXR.File(p).channels()
    if 'RGBA' in ch:
        px = ch['RGBA'].pixels
    elif 'RGB' in ch:
        rgb = ch['RGB'].pixels
        px = np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,), rgb.dtype)], 2)
    else:
        raise RuntimeError(f'Could not read baked EXR pixels: {p}')
    h, w = px.shape[:2]
    return np.ascontiguousarray(px[::-1].astype(np.float32)).reshape(-1, 4), w, h


def ocio_config():
    """Blender's own OCIO config: $OCIO, else the datafiles next to the bundled Python (<blender>/5.3/python)"""
    return os.environ.get('OCIO') or os.path.join(sys.prefix, '..', 'datafiles', 'colormanagement', 'config.ocio')


def _write_exr_rgb(p, rgb, w, h):
    """float32 RGB, no compression, same header as Blender's image.save (bottom row first in `rgb`).
    Blender's image.new() image is in the sRGB colour space and saves the pixels sRGB-encoded (the header says
    colorInteropID srgb_rec709_display; Blender decodes them again on load). The Blender path always did this, so
    the values are encoded here too (OCIO Linear Rec.709 -> sRGB, the same transform: measured max diff 0)."""
    import PyOpenColorIO as OCIO
    px = np.ascontiguousarray(rgb.reshape(h, w, 3)[::-1], dtype=np.float32)
    OCIO.Config.CreateFromFile(ocio_config()).getProcessor('Linear Rec.709', 'sRGB').getDefaultCPUProcessor().applyRGB(px)
    hd = {'compression': OpenEXR.NO_COMPRESSION, 'type': OpenEXR.scanlineimage,
          'Software': 'Blender 5.3.0', 'colorInteropID': 'srgb_rec709_display'}
    OpenEXR.File(hd, {'RGB': px}).write(p)


def load(p):
    """RGB and the written mask. Bakes from combined_setup.py carry coverage in alpha
    (0 = never written); older bakes have alpha 1 everywhere and fall back to RGB > 0."""
    if bpy:
        im = bpy.data.images.load(p)
        try:
            w, h = im.size
            if not w or not h or len(im.pixels) != w * h * 4:
                raise RuntimeError(f'Could not read baked EXR pixels: {p}')
            a = np.empty(w * h * 4, np.float32)
            im.pixels.foreach_get(a)
        finally:
            bpy.data.images.remove(im)
        a = a.reshape(-1, 4)
    else:
        a, w, h = _read_exr_rgba(p)
    # LM_ALPHA_COVERAGE=1 (GLIM): the alpha is the coverage whatever it holds, also a tile that is covered everywhere
    alpha_cov = bool((a[:, 3] <= 0).any()) or os.environ.get('LM_ALPHA_COVERAGE') == '1'
    rgb = a[:, :3]
    peak = np.maximum(np.maximum(rgb[:, 0], rgb[:, 1]), rgb[:, 2])      # == rgb.max(1), without the strided reduce
    lit = a[:, 3] > 0
    written = lit if alpha_cov else peak > 0
    print('BAKED_TILE', os.path.basename(p), json.dumps({
        'written': round(float(lit.mean()), 3),
        'mean': round(float(rgb[lit].mean()) if lit.any() else 0.0, 4),
        'written_black_texels': int((lit & (peak <= 0)).sum()),
    }), flush=True)
    return rgb, peak, written, alpha_cov, w, h


def save(p, rgb, w, h):
    if not bpy:
        return _write_exr_rgb(p, rgb, w, h)
    im = bpy.data.images.new('o', w, h, alpha=False, float_buffer=True)
    rgba = np.ones((len(rgb), 4), np.float32); rgba[:, :3] = rgb
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = p; im.file_format = 'OPEN_EXR'
    im.save()
    bpy.data.images.remove(im)


tiles = sorted(int(m.group(1)) for f in os.listdir(src)
               if (m := re.match(re.escape(prefix) + r'\.(\d{4})\.exr$', f)))
base = [t for t in tiles if t < 1001 + 10 * b_rows]
if os.environ.get('LM_POST_TILES'):              # one process per tile (run_pipeline runs them side by side)
    base = [t for t in base if str(t) in os.environ['LM_POST_TILES'].split(',')]
stats = {}
for t in base:
    a, peak_a, wa, cov_a, w, h = load(os.path.join(src, f'{prefix}.{t}.exr'))
    tb = t + 10 * b_rows
    # Written texels at exactly 0 are not shadows: at 64-128 spp with indirect light a lit
    # surface never sums to 0 (11-17 run: 1.51 M space texels at 0 against 85 k in (0, 1e-3)).
    # They are texels whose sample point lies inside / under other geometry, so they are
    # filled like unwritten ones; both counts are kept in the stats.
    st = {'coverage': 'alpha' if cov_a else 'rgb>0 (legacy bake)', 'unwritten': round(float((~wa).mean()), 4),
          'written_zero': round(float((wa & (peak_a <= 0)).mean()), 4),
          'written_below_1e-3': round(float((wa & (peak_a > 0) & (peak_a < 1e-3)).mean()), 4)}
    wa, st['zero_buried'] = known_mask(peak_a, wa, w, h)
    del peak_a
    st['front_zero'] = round(float((~wa).mean()), 4)
    if tb in tiles:
        b, peak_b, wb, _, bw, bh = load(os.path.join(src, f'{prefix}.{tb}.exr'))
        if (bw, bh) != (w, h):
            raise RuntimeError(f'Mismatched dimensions for {prefix} tiles {t} and {tb}')
        wb, _ = known_mask(peak_b, wb, w, h)
        del peak_b
        known = wa | wb
        pick_b = box3(b.mean(1)[:, None], wb, w, h)[:, 0] > box3(a.mean(1)[:, None], wa, w, h)[:, 0]
        pick_b &= wb                                   # never pick an unwritten back texel
        pick_b |= ~wa & wb                             # front unwritten, back written
        v = np.where(pick_b[:, None], b, a)
        written = np.where(pick_b, wb, wa)
        st.update(back_picked=round(float(pick_b[known].mean()), 4) if known.any() else 0,
                  both_zero=round(float((~known).mean()), 4))
    else:
        v, written = a, wa
    v3, m2 = v.reshape(h, w, 3), written.reshape(h, w)
    if EDGE_LEAK > 0:
        m2, st['rim_leak_filled'] = drop_leaks(v3, m2)
    src_v = masked_mean(v3, m2, 2) if FILL_SRC == 'smooth' else v3
    filled = fill(src_v.reshape(-1, 3), m2.ravel(), w, h)
    out = np.where(m2.ravel()[:, None], v, filled)
    st['zero_after_fill'] = round(float((out.max(1) <= 0).mean()), 6)
    save(os.path.join(dst, f'{prefix}.{t}.exr'), out, w, h)
    stats[t] = st
sfx = '_' + os.environ['LM_POST_TILES'].replace(',', '_') if os.environ.get('LM_POST_TILES') else ''
json.dump(stats, open(os.path.join(dst, f'{prefix}_post_stats{sfx}.json'), 'w'), indent=1)
print('POST', prefix, len(base), 'tiles', json.dumps({k: stats[k] for k in list(stats)[:3]}), flush=True)
