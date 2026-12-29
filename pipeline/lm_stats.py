"""Brightness distribution of the denoised Combined lightmaps (scene linear), for the viewer's
Light Strength mode: bright-area mask thresholds and the shadow pivot.
Run: blender -b --factory-startup --python lm_stats.py -- <web_dir> <dn_exr> [<dn_exr> ...]
Writes manifest.combined.stats = {p10, p25, p50, p75, p90, p99} of the texel luminance
(texels > 0 only; the fill makes every face texel > 0), all sheets together and per sheet kind."""
import bpy, sys, os, json
import numpy as np

args = sys.argv[sys.argv.index('--') + 1:]
web, paths = args[0], args[1:]
Q = (10, 25, 50, 75, 90, 99)
vals = {'all': [], 'space': [], 'furniture': []}
for p in paths:
    im = bpy.data.images.load(p)
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im)
    a = a.reshape(-1, 4)[:, :3]
    y = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    y = y[y > 0]
    y = y[:: max(len(y) // 2_000_000, 1)]                     # a 2 M sample per sheet is plenty
    kind = 'space' if os.path.basename(p).startswith('Space') else 'furniture'
    vals[kind].append(y); vals['all'].append(y)
stats = {}
for k, v in vals.items():
    if v:
        v = np.concatenate(v)
        stats[k] = {f'p{q}': round(float(np.percentile(v, q)), 4) for q in Q}
mp = os.path.join(web, 'manifest.json')
m = json.load(open(mp))
m.setdefault('combined', {})['stats'] = stats
json.dump(m, open(mp, 'w'), ensure_ascii=False)
print('LM_STATS', json.dumps(stats), flush=True)
