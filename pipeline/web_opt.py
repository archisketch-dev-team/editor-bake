"""Web / mobile delivery build (run after the bake export + lm_compress.py).

Same idea as the Archilogic viewer (preview textures first, GPU-compressed textures, compressed
geometry, a triangle budget for mobile), built with standard tools:
  geometry : gltfpack (meshoptimizer)  -cc  -> furniture_high.opt.glb   (EXT_meshopt_compression)
  mobile   : gltfpack -si LOD           -> furniture_mobile.glb        (simplified, same names / UVs)
  textures : toktx -> KTX2 (BasisU): colour = ETC1S (small), data / lightmap = UASTC + zstd,
             mipmaps generated, bottom-left origin (= three's flipY for PNG/JPG)
  previews : 64 px (material) / 128 px (lightmap) images, shown until the KTX2 arrives
manifest.json gets "delivery": {...} and index.html uses it when present.
Run: python3 web_opt.py [web_dir]
"""
import concurrent.futures as cf
import hashlib
import shutil
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

if len(sys.argv) < 2:
    raise SystemExit('usage: web_opt.py <web_dir>  (env EB_WEBOPT_TOOLS, WEB_ASSET_STORE)')
WEB = Path(sys.argv[1])
# gltfpack + KTX-Software (toktx) install dir: <T>/gltfpack, <T>/ktx/bin/toktx, <T>/ktx/lib
T = Path(os.environ.get('EB_WEBOPT_TOOLS', str(Path.home() / '.local/webopt')))
GLTFPACK = str(T / 'gltfpack')
TOKTX = str(T / 'ktx/bin/toktx')
ENV = {**os.environ, 'LD_LIBRARY_PATH': str(T / 'ktx/lib')}
MOBILE_RATIO = float(os.environ.get('WEB_MOBILE_RATIO', 0.25))
JOBS = int(os.environ.get('WEB_JOBS', 8))
if not os.environ.get('WEB_ASSET_STORE'):
    raise SystemExit('web_opt: set WEB_ASSET_STORE (content-addressed KTX2 store for material textures)')
STORE = Path(os.environ['WEB_ASSET_STORE'])
ENC_VERSION = 'etc1s-q160|uastc2-z18|m512|v1'
STATS = {'store_hit': 0, 'store_miss': 0}
t0 = time.perf_counter()
man = json.loads((WEB / 'manifest.json').read_text())
rep = {}


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    if r.returncode:
        raise RuntimeError(' '.join(cmd) + '\n' + r.stderr[-800:])
    return r


# ---- geometry ----
src = WEB / man['furniture_high']['model']
GP = [GLTFPACK, '-kn', '-km', '-ke', '-kv', '-vtf', '-vpf', '-vp', '16', '-cc']   # keep names / materials / unused UV2, float UVs
# -vpf -vp 16: float positions with a 16-bit mantissa. -vpf alone keeps the default 14 bits: positions
# ~145 scene units snapped to a 1.56 mm grid on the web (measured 2026-11-18, kitchen upper cabinet
# archi_7.001 / archi_22.001 0.65 mm apart in Blender, 0 or 1.56 mm on the web) and z-fought again.
# 16 bits: 0.2 mm grid.
# -vpf: float positions. The default 14-bit position grid over the whole flat (~25 m) is ~1.5 mm, so the
# 0.5 mm rear push of coplanar furniture skins (furn_lm) snapped back to 0 and z-fought on the web
# (kitchen worktop archi_77 / archi_11, plinth archi_7 / archi_22); Blender showed them apart.
run(GP + ['-i', str(src), '-o', str(WEB / 'furniture_high.opt.glb')])
run(GP + ['-si', str(MOBILE_RATIO), '-i', str(src), '-o', str(WEB / 'furniture_mobile.glb')])
for nm in ('furniture_high.opt.glb', 'furniture_mobile.glb'):
    rep[nm] = round((WEB / nm).stat().st_size / 1e6, 1)
rep['source_glb_MB'] = round(src.stat().st_size / 1e6, 1)
print('WEB_OPT geometry', rep, round(time.perf_counter() - t0, 1), 's', flush=True)

# ---- textures: which are colour (sRGB, ETC1S) and which are data (linear, UASTC) ----
kind = {}
alpha_a = set()       # textures whose A channel is the material alpha: must keep RGBA (was dropped to RGB -> glass opaque)
for e in man['furniture_high']['meshes']:
    h = e.get('high') or {}
    for k in ('color', 'emit'):
        if h.get(k):
            kind[h[k]] = 'srgb'
    for k in ('normal', 'rome', 'alpha_tex'):
        if h.get(k):
            kind.setdefault(h[k], 'data')
    if h.get('alpha_tex') and h.get('alpha_ch', 'a') == 'a':
        alpha_a.add(h['alpha_tex'])
for e in man['meshes']:                       # space materials
    for k in ('color',):
        if e.get(k):
            kind[e[k]] = 'srgb'
    if e.get('normal'):
        kind.setdefault(e['normal'], 'data')
ext = man.get('lm_ext', 'png')
import re as _re
_SHEET = _re.compile(r'^[a-z]+(_[a-z]+)*\.\d{4}\.' + ext + '$')   # sheets only, not previews (_p) / temp
for p in sorted((WEB / 'lm').glob(f'*shade.*.{ext}')):
    if _SHEET.match(p.name):
        kind[f'lm/{p.name}'] = 'lightmap'
for p in sorted((WEB / 'lm').glob(f'*lamp.*.{ext}')) + sorted((WEB / 'lm').glob(f'*alpha.*.{ext}')):
    if _SHEET.match(p.name):
        kind[f'lm/{p.name}'] = 'lightmap'
# one Combined bake (manifest 'combined'): 4096 sheets in lmc/, UASTC like the lightmaps,
# plus a 2048 _m.ktx2 for mobile (a 4096 UASTC sheet is ~16 MB of GPU memory each)
COMB_MOBILE_PX = int(os.environ.get('WEB_COMB_MOBILE_PX', 2048))
if man.get('combined'):
    for p in sorted((WEB / 'lmc').glob('*_combined.*.png')) + sorted((WEB / 'lmc').glob('*_alpha.*.png')):
        if not p.stem.endswith(('_p', '_ktxsrc')):
            kind[f'lmc/{p.name}'] = 'combined'


def encode(rel):
    srcp = WEB / rel
    if not srcp.exists():
        return rel, None
    out = srcp.with_suffix('.ktx2')
    prev = srcp.with_name(srcp.stem + '_p.jpg' if kind[rel] == 'srgb' else srcp.stem + '_p.png')
    mob = srcp.with_name(srcp.stem + '_m.ktx2')
    # Material textures: content-addressed store (sha1 of the source image + encoder
    # settings). The same uploaded texture in any furniture / scene is encoded once; the
    # store layout is what goes to S3 next to the model (bake-assets/tex/<sha1>/...), so a
    # bake only copies. Lightmaps change every bake and are always encoded.
    key = None
    if kind[rel] not in ('lightmap', 'combined'):
        key = hashlib.sha1(srcp.read_bytes() + (kind[rel] + ENC_VERSION + ('|rgba' if rel in alpha_a else '')).encode()).hexdigest()
        sd = STORE / key[:2] / key
        names = {'full.ktx2': out, 'm.ktx2': mob, 'p' + prev.suffix: prev}
        if all((sd / n).exists() for n in names):
            for n, dst in names.items():
                shutil.copyfile(sd / n, dst)
            STATS['store_hit'] += 1
            return rel, (srcp.stat().st_size, out.stat().st_size, prev.stat().st_size)
        STATS['store_miss'] += 1
    im = Image.open(srcp)
    im.load()
    tmp = srcp.with_name(srcp.stem + '_ktxsrc.png')
    mode = 'RGBA' if im.mode in ('RGBA', 'LA', 'P') and ('shade' in rel or rel in alpha_a) else ('RGB' if kind[rel] != 'lightmap' or im.mode != 'L' else 'L')
    im.convert(mode).save(tmp)
    w, h = im.size
    if w % 4 or h % 4:
        # BasisU / S3TC blocks are 4x4: other sizes failed to upload (GL_INVALID_OPERATION)
        w4, h4 = max(4, (w + 3) // 4 * 4), max(4, (h + 3) // 4 * 4)
        im.convert(mode).resize((w4, h4), Image.LANCZOS).save(tmp)
    small = 64 if kind[rel] not in ('lightmap', 'combined') else 128
    pv = im.convert('RGBA' if mode == 'RGBA' else 'RGB').resize((max(1, w * small // max(w, h)), max(1, h * small // max(w, h))), Image.LANCZOS)
    pv.convert('RGB').save(prev, quality=80) if prev.suffix == '.jpg' else pv.save(prev)
    if kind[rel] == 'srgb':
        enc = ['--encode', 'etc1s', '--clevel', '2', '--qlevel', '160', '--assign_oetf', 'srgb']
    else:
        enc = ['--encode', 'uastc', '--uastc_quality', '2', '--zcmp', '18', '--assign_oetf', 'linear']
    run([TOKTX, '--t2', '--genmipmap', '--lower_left_maps_to_s0t0', *enc, str(out), str(tmp)])
    if kind[rel] == 'combined':
        mw, mh = Image.open(tmp).size
        k = min(1.0, COMB_MOBILE_PX / max(mw, mh))
        if k < 1.0:
            Image.open(tmp).resize((int(mw * k) // 4 * 4, int(mh * k) // 4 * 4), Image.LANCZOS).save(tmp)
        run([TOKTX, '--t2', '--genmipmap', '--lower_left_maps_to_s0t0', *enc, str(mob), str(tmp)])
    elif kind[rel] != 'lightmap':
        # mobile: material textures at most 512 px (_m.ktx2), lightmaps stay 1K
        mw, mh = Image.open(tmp).size
        k = min(1.0, 512 / max(mw, mh))
        if k < 1.0:
            m4 = (max(4, int(mw * k) // 4 * 4), max(4, int(mh * k) // 4 * 4))
            Image.open(tmp).resize(m4, Image.LANCZOS).save(tmp)
        run([TOKTX, '--t2', '--genmipmap', '--lower_left_maps_to_s0t0', *enc,
             str(srcp.with_name(srcp.stem + '_m.ktx2')), str(tmp)])
    tmp.unlink()
    if key:
        sd = STORE / key[:2] / key
        sd.mkdir(parents=True, exist_ok=True)
        for n, src_f in (('full.ktx2', out), ('m.ktx2', mob), ('p' + prev.suffix, prev)):
            shutil.copyfile(src_f, sd / n)
        (sd / 'meta.json').write_text(json.dumps({'kind': kind[rel], 'source': rel, 'size': [w, h], 'enc': ENC_VERSION}))
    return rel, (srcp.stat().st_size, out.stat().st_size, prev.stat().st_size)


done = {}
with cf.ThreadPoolExecutor(JOBS) as ex:
    for rel, r in ex.map(encode, sorted(kind)):
        if r:
            done[rel] = r
tot = lambda i, sel: round(sum(v[i] for k, v in done.items() if sel(k)) / 1e6, 1)
rep['textures'] = {
    'count': len(done),
    'material_src_MB': tot(0, lambda k: not k.startswith('lm/')), 'material_ktx2_MB': tot(1, lambda k: not k.startswith('lm/')),
    'lightmap_src_MB': tot(0, lambda k: k.startswith('lm/')), 'lightmap_ktx2_MB': tot(1, lambda k: k.startswith('lm/')),
    'preview_MB': tot(2, lambda k: True)}
man['delivery'] = {'version': int(time.time()), 'high_model': 'furniture_high.opt.glb', 'mobile_model': 'furniture_mobile.glb',
                   'mobile_ratio': MOBILE_RATIO, 'ktx2': sorted(done), 'kinds': {k: kind[k] for k in done}}
(WEB / 'manifest.json').write_text(json.dumps(man))
rep['asset_store'] = STATS
rep['seconds'] = round(time.perf_counter() - t0, 1)
print('WEB_OPT', json.dumps(rep), flush=True)
