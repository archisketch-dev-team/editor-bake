"""Lighter lightmap files for the web (run after furn_web.py / web_export.py).

Measured on the 169 sheets (lm_fmt_test.py): PNG as written 51.9 MB, PNG level 9
31.9 MB, WebP lossless 25.3 MB (bit-exact), JPEG q92 23.1 MB (error p99 12, max 49),
WebP q90 9.4 MB (error max 236). WebP lossless: half the size, no loss.
Grey sheets (shadow / ao / alpha / edge) are stored as one channel.
<name>.png -> <name>.webp; manifest.json gets "lm_ext": "webp" (index.html swaps it).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WEB = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/mnt/d/bake-20261110/web')
LM = WEB / 'lm'
GREY = ('shadow', 'ao', 'alpha', 'edge')
before = after = n = 0
for p in sorted(LM.glob('*.png')):
    if '_p.' in p.name or '_ktxsrc' in p.name:
        continue                                 # web_opt previews / temp files stay PNG
    kind = p.stem.split('.')[0].split('_')[-1]
    im = Image.open(p)
    if kind == 'shade':                          # one-sheet shade keeps A (space edge)
        src = np.asarray(im.convert('RGBA'))
    else:
        rgb = np.asarray(im.convert('RGB'))
        src = rgb[..., 0] if kind in GREY else rgb
    q = p.with_suffix('.webp')
    Image.fromarray(src).save(q, 'WEBP', lossless=True, method=4)
    before += p.stat().st_size
    after += q.stat().st_size
    p.unlink()
    n += 1
print(f'LM_COMPRESS {n} sheets {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB (WebP lossless)', flush=True)
m = WEB / 'manifest.json'
j = json.loads(m.read_text())
j['lm_ext'] = 'webp'
j['shade'] = any(LM.glob('*shade.*.webp'))
import json as _j2
j['shade_params'] = _j2.loads(Path('/mnt/c/Users/archi/.kiro/crew/scratch/shade_params.json').read_text())
m.write_text(json.dumps(j))
