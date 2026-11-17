"""Combined bake post step: lit side per texel + fill of unwritten texels.

For every base tile t: a = <prefix>.t.exr (front), b = <prefix>.(t + 10*B_ROWS).exr (flipped
copy, if baked). The side with the brighter 3x3 mean (written texels only) is kept, as in
furn_web.py (a per-texel max flips between neighbours: salt and pepper). Texels never written
(alpha 0 in the bake; older bakes without coverage alpha: RGB 0) and written texels at exactly
0 (sample point buried in other geometry; sub-texel faces, faces closed on both sides, UV gaps) are
filled from their written neighbours (furn_web.fill, 4-neighbour average, repeated).
Run: blender -b --factory-startup --python combined_post.py -- <in_dir> <out_dir> <prefix> [b_rows]
"""
import json, os, re, sys
import bpy
import numpy as np

args = sys.argv[sys.argv.index('--') + 1:]
src, dst, prefix = args[:3]
b_rows = int(args[3]) if len(args) > 3 else 3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
    for _ in range(iterations):
        if m.all():
            break
        acc = np.zeros_like(v); cnt = np.zeros((h, w, 1), np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sm = np.roll(m, (dy, dx), (0, 1))[..., None]
            acc += np.roll(v, (dy, dx), (0, 1)) * sm; cnt += sm
        grow = (~m) & (cnt[..., 0] > 0)
        v[grow] = acc[grow] / cnt[grow]; m |= grow
    if return_mask:
        return v.reshape(values.shape), m.ravel()
    return v.reshape(values.shape)


def load(p):
    """RGB and the written mask. Bakes from combined_setup.py carry coverage in alpha
    (0 = never written); older bakes have alpha 1 everywhere and fall back to RGB > 0."""
    im = bpy.data.images.load(p); w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    a = a.reshape(-1, 4)
    alpha_cov = bool((a[:, 3] <= 0).any())
    written = a[:, 3] > 0 if alpha_cov else a[:, :3].max(1) > 0
    return a[:, :3], written, alpha_cov, w, h


def save(p, rgb, w, h):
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
    a, wa, cov_a, w, h = load(os.path.join(src, f'{prefix}.{t}.exr'))
    tb = t + 10 * b_rows
    # Written texels at exactly 0 are not shadows: at 64-128 spp with indirect light a lit
    # surface never sums to 0 (11-17 run: 1.51 M space texels at 0 against 85 k in (0, 1e-3)).
    # They are texels whose sample point lies inside / under other geometry, so they are
    # filled like unwritten ones; both counts are kept in the stats.
    st = {'coverage': 'alpha' if cov_a else 'rgb>0 (legacy bake)', 'unwritten': round(float((~wa).mean()), 4),
          'written_zero': round(float((wa & (a.max(1) <= 0)).mean()), 4),
          'written_below_1e-3': round(float((wa & (a.max(1) > 0) & (a.max(1) < 1e-3)).mean()), 4)}
    wa &= a.max(1) > 0
    st['front_zero'] = round(float((~wa).mean()), 4)
    if tb in tiles:
        b, wb, _, _, _ = load(os.path.join(src, f'{prefix}.{tb}.exr'))
        wb &= b.max(1) > 0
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
    out = fill(v, written, w, h)
    st['zero_after_fill'] = round(float((out.max(1) <= 0).mean()), 6)
    save(os.path.join(dst, f'{prefix}.{t}.exr'), out, w, h)
    stats[t] = st
sfx = '_' + os.environ['LM_POST_TILES'].replace(',', '_') if os.environ.get('LM_POST_TILES') else ''
json.dump(stats, open(os.path.join(dst, f'{prefix}_post_stats{sfx}.json'), 'w'), indent=1)
print('POST', prefix, len(base), 'tiles', json.dumps({k: stats[k] for k in list(stats)[:3]}), flush=True)
