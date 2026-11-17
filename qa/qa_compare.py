"""Pairwise image comparison of the QA renders (PIL)."""
import json, sys
import numpy as np
from PIL import Image

D = '/mnt/c/Users/archi/.kiro/crew/scratch/qa'
views = ['sofa', 'sofa_base', 'kitchen', 'bed', 'bed_base', 'wardrobe', 'lamp_curtain']
pairs = [('old_raw', 'new_raw'), ('old_fin', 'new_fin'), ('new_raw', 'new_fin')]
out = {}
for v in views:
    img = {k: np.asarray(Image.open(f'{D}/{k}_{v}.png').convert('RGB'), np.float32) for k in ('old_raw', 'new_raw', 'old_fin', 'new_fin')}
    r = {k: {'black_pct': round(float((a.mean(2) < 8).mean() * 100), 2)} for k, a in img.items()}
    for a, b in pairs:
        d = np.abs(img[a] - img[b]).mean(2)
        r[f'{a}_vs_{b}'] = {'mean_abs': round(float(d.mean()), 2), 'pct_gt16': round(float((d > 16).mean() * 100), 2)}
    out[v] = r
    # side by side: old_fin | new_fin | |diff| x4
    d = np.clip(np.abs(img['old_fin'] - img['new_fin']) * 4, 0, 255)
    Image.fromarray(np.concatenate([img['old_fin'], img['new_fin'], d], 1).astype(np.uint8)).save(f'{D}/cmp_{v}.jpg', quality=80)
    Image.fromarray(np.concatenate([img['old_raw'], img['new_raw']], 1).astype(np.uint8)).save(f'{D}/raw_{v}.jpg', quality=80)
print(json.dumps(out, indent=0))
