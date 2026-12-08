"""Brightness distribution of the denoised Combined lightmaps (scene linear), for the viewer's
Light Strength mode: bright-area mask thresholds and the shadow pivot.
Run: blender -b --factory-startup --python lm_stats.py -- <web_dir> [--hist <furn_placement.json> <out.npz>]
     [--merge <reuse plan.json> <base hist.npz>] <dn_exr> [<dn_exr> ...]
Writes manifest.combined.stats = {p10, p25, p50, p75, p90, p99} of the texel luminance
(texels > 0 only; the fill makes every face texel > 0), all sheets together and per sheet kind.
--hist also stores a luminance histogram per furniture atlas block (block + half the gap around it), for the
next partial rebake (pipeline/reuse_plan.py).
--merge (partial rebake): the sheets hold only the rebaked blocks, so the histograms of the kept blocks come from
the base bake and the stats are read from histograms, with the same 2 M-per-sheet weighting as a full bake."""
import bpy, sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reuse_plan as rp  # noqa: E402

args = sys.argv[sys.argv.index('--') + 1:]
web, args = args[0], args[1:]
place = hist_out = plan = base_hist = None
while args and args[0].startswith('--'):
    if args[0] == '--hist':
        place, hist_out, args = json.load(open(args[1])), args[2], args[3:]
    elif args[0] == '--merge':
        plan, base_hist, args = json.load(open(args[1])), np.load(args[2])['hist'], args[3:]
    else:
        raise SystemExit(f'lm_stats: unknown option {args[0]}')
paths = args
if plan is not None and place is None:
    raise SystemExit('lm_stats: --merge needs --hist')
Q = (10, 25, 50, 75, 90, 99)
SAMPLE = 2_000_000
vals = {'all': [], 'space': [], 'furniture': []}
blocks = np.zeros((len(place['place']) if place else 0, rp.NB), np.int64)
space_hist = []
for p in paths:
    im = bpy.data.images.load(p)
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im)
    a = a.reshape(-1, 4)[:, :3]
    y = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    del a
    kind = 'space' if os.path.basename(p).startswith('Space') else 'furniture'
    if place is not None and kind == 'furniture':
        tile = rp.page(int(os.path.basename(p).split('.')[-2]))
        img = y.reshape(h, w)
        for i, px in enumerate(place['place']):
            if int(px[0]) == tile:
                rows, cols = rp.block_rows([int(v) for v in px], w, place['gap'])
                blocks[i] = rp.hist(img[rows, cols].ravel())
    y = y[y > 0]
    if plan is not None and kind == 'space':
        space_hist.append(rp.hist(y) / max(len(y) // SAMPLE, 1))
    y = y[:: max(len(y) // SAMPLE, 1)]                         # a 2 M sample per sheet is plenty
    vals[kind].append(y); vals['all'].append(y)
stats = {}
if plan is None:
    for k, v in vals.items():
        if v:
            v = np.concatenate(v)
            stats[k] = {f'p{q}': round(float(np.percentile(v, q)), 4) for q in Q}
else:
    for new_id, base_id, _base_px, _new_px in plan.get('clean_pieces', []):
        blocks[new_id] = base_hist[base_id]
    furn = np.zeros(rp.NB)
    for tile in sorted({int(px[0]) for px in place['place']}):
        sheet = blocks[[i for i, px in enumerate(place['place']) if int(px[0]) == tile]].sum(0)
        furn += sheet / max(int(sheet.sum()) // SAMPLE, 1)
    if vals['space']:
        stats['space'] = {f'p{q}': round(float(np.percentile(np.concatenate(vals['space']), q)), 4) for q in Q}
    if furn.sum():
        stats['furniture'] = rp.percentiles(furn, Q)
    stats['all'] = rp.percentiles(furn + sum(space_hist, np.zeros(rp.NB)), Q)
if hist_out:
    np.savez_compressed(hist_out, hist=blocks.astype(np.uint32), nb=rp.NB, lo=rp.LOG_LO, hi=rp.LOG_HI)
mp = os.path.join(web, 'manifest.json')
m = json.load(open(mp))
m.setdefault('combined', {})['stats'] = stats
json.dump(m, open(mp, 'w'), ensure_ascii=False)
print('LM_STATS', json.dumps(stats), 'merged' if plan is not None else '', flush=True)
