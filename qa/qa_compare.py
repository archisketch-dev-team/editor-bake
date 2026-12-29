"""Image comparison of two sets of QA renders (qa_render.py), per fixed view.
Run: python3 qa_compare.py <ref_prefix> <new_prefix> <out_dir>
     (files are <prefix>_<view>.png; writes cmp_<view>.jpg = ref | new | |diff| x4, and qa_compare.json)
Exit 4 when a view's mean |diff| is above its limit: QA_MAX_MEAN (default 3.0 / 255), per view
from QA_VIEW_LIMITS. bed_base defaults to 16: its texels are Monte Carlo noise in indirect-only
light that the denoiser keeps (11-17: per-point ratio 0.5-1.7 between two bakes of the same
geometry, same mean), so two bakes differ there by 13-15 even when nothing changed."""
import json, os, sys
import numpy as np
from PIL import Image

ref, new, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
VIEWS = ['sofa', 'sofa_base', 'kitchen', 'bed', 'bed_base', 'wardrobe', 'lamp_curtain']
LIMIT = float(os.environ.get('QA_MAX_MEAN', 3.0))
VIEW_LIMIT = {'bed_base': 16.0}
for kv in filter(None, os.environ.get('QA_VIEW_LIMITS', '').split(',')):
    k, v = kv.split('=')
    VIEW_LIMIT[k] = float(v)
res, failed = {}, []
for v in VIEWS:
    a = np.asarray(Image.open(f'{ref}_{v}.png').convert('RGB'), np.float32)
    b = np.asarray(Image.open(f'{new}_{v}.png').convert('RGB'), np.float32)
    d = np.abs(a - b).mean(2)
    res[v] = {'mean_abs': round(float(d.mean()), 2), 'pct_gt16': round(float((d > 16).mean() * 100), 2),
              'black_pct_ref': round(float((a.mean(2) < 8).mean() * 100), 2),
              'black_pct_new': round(float((b.mean(2) < 8).mean() * 100), 2),
              'mean_ref': round(float(a.mean()), 1), 'mean_new': round(float(b.mean()), 1)}
    lim = VIEW_LIMIT.get(v, LIMIT)
    res[v]['limit'] = lim
    if res[v]['mean_abs'] > lim:
        failed.append(v)
    Image.fromarray(np.concatenate([a, b, np.clip(np.abs(a - b) * 4, 0, 255)], 1).astype(np.uint8)).save(
        os.path.join(out, f'cmp_{v}.jpg'), quality=80)
res['_failed'] = failed
json.dump(res, open(os.path.join(out, 'qa_compare.json'), 'w'), indent=1)
print('QA_COMPARE', json.dumps(res), flush=True)
sys.exit(4 if failed else 0)
