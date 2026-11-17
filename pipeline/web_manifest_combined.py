"""Point the viewer manifest at the Combined bake sheets in lmc/ (was inline in web4k2.sh).
Run: python3 web_manifest_combined.py <web_dir> <furniture_spp> <space_spp>"""
import json, sys
from pathlib import Path

web, fspp, sspp = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
p = web / 'manifest.json'
m = json.loads(p.read_text())
m['delivery'] = None          # web_opt.py writes it again
m['shade'] = False
m['combined'] = {'space': 'lmc/Space_Lightmap_combined', 'furniture': 'lmc/Furniture_High_combined',
                 'alpha': 'lmc/Furniture_High_alpha',
                 '_note': f'4096 Combined bake: furniture {fspp} spp (open sheets both sides), space {sspp} spp; '
                          'fill (coverage alpha), OIDN, AgX High Contrast'}
p.write_text(json.dumps(m, ensure_ascii=False))
print('MANIFEST combined, furniture tiles', sorted({x['tile'] for x in m['furniture_high']['meshes']}), flush=True)
