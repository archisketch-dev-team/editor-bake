"""Point the viewer manifest at the Combined bake sheets in lmc/ (was inline in web4k2.sh).
Run: python3 web_manifest_combined.py <web_dir> <furniture_spp> <space_spp>   (after furn_web.py)
     python3 web_manifest_combined.py <web_dir> --alpha                       (after the bake, when it made an
                                                                               opacity sheet; delivery is kept)
Without an opacity sheet the viewer reads each material's own alpha (uAlphaTex / uAlpha)."""
import json, sys
from pathlib import Path

web = Path(sys.argv[1])
p = web / 'manifest.json'
m = json.loads(p.read_text())
if sys.argv[2] == '--alpha':
    m['combined']['alpha'] = 'lmc/Furniture_High_alpha'
else:
    fspp, sspp = sys.argv[2], sys.argv[3]
    m['delivery'] = None          # web_opt.py writes it again
    m['shade'] = False
    m['combined'] = {'space': 'lmc/Space_Lightmap_combined', 'furniture': 'lmc/Furniture_High_combined',
                     '_note': f'4096 Combined bake: furniture {fspp} spp (open sheets both sides), space {sspp} spp; '
                              'fill (coverage alpha), OIDN, AgX High Contrast'}
p.write_text(json.dumps(m, ensure_ascii=False))
print('MANIFEST combined', 'alpha' in m['combined'], 'furniture tiles',
      sorted({x['tile'] for x in m['furniture_high']['meshes']}), flush=True)
