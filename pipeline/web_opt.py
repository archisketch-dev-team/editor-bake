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
# WEB_ENC_FAST=1: (a) a mobile texture that would be the same size as the full one is copied instead of encoded again
# (byte-identical output: dev YZxm 7 of 9 lightmap sheets, 33 s of CPU), (b) biggest sources are encoded first.
# WEB_MIP_FILTER=<name>: toktx mipmap filter (default: toktx's lanczos4). Changes the pixels of every mip level, so it is
# off unless named; box is ~35 % faster on the 4096 sheets but its mips differ (L1 PSNR 38-55 dB vs lanczos4).
ENC_FAST = os.environ.get('WEB_ENC_FAST') == '1'
MIP_FILTER = ['--filter', os.environ['WEB_MIP_FILTER']] if os.environ.get('WEB_MIP_FILTER') else []
ENC_VERSION = 'etc1s-q160|uastc2-z18|m512|v1'
STATS = {'store_hit': 0, 'store_miss': 0}
# Shared copy of STORE in S3 (WEB_ASSET_STORE_S3 = '<bucket>/<prefix>', set by tools/bake_project.sh). A queue worker
# starts with an empty disk, so without it every bake encoded every material texture again (dev YZxm 2026-12-08:
# 111 of 117 textures, 60 s of the 226 s pipeline, before the bake could start). An entry is <key[:2]>/<key>/ with the
# three outputs and meta.json last (meta.json marks a complete entry). Any S3 error falls back to encoding.
S3_STORE = os.environ.get('WEB_ASSET_STORE_S3', '').strip('/')
S3_WRITE = os.environ.get('WEB_ASSET_STORE_S3_WRITE') == '1'
_s3 = {}


def s3_client():
    if 'c' not in _s3:
        try:
            import boto3
            _s3['c'] = boto3.client('s3')
        except Exception as error:      # no boto3 / no credentials: local store only
            print('WEB_OPT shared store off:', error, flush=True)
            _s3['c'] = None
    return _s3['c']


def s3_get(key, names, sd):
    """True after copying a complete shared entry into the local store folder sd"""
    c = s3_client() if S3_STORE else None
    if c is None:
        return False
    bucket, _, prefix = S3_STORE.partition('/')
    base = f'{prefix}/{key[:2]}/{key}'
    try:
        c.head_object(Bucket=bucket, Key=f'{base}/meta.json')
    except Exception as error:
        code = getattr(error, 'response', {}).get('Error', {}).get('Code')
        STATS['s3_miss' if code in ('404', 'NoSuchKey', 'NotFound') else 's3_err'] += 1
        return False
    try:
        sd.mkdir(parents=True, exist_ok=True)
        for n in list(names) + ['meta.json']:
            tmp = sd / f'{n}.s3tmp'
            c.download_file(bucket, f'{base}/{n}', str(tmp))
            tmp.replace(sd / n)
    except Exception as error:
        print('WEB_OPT shared store get', key, error, flush=True)
        STATS['s3_err'] += 1
        return False
    STATS['s3_hit'] += 1
    return True


def s3_put(key, sd, names):
    c = s3_client() if (S3_STORE and S3_WRITE) else None
    if c is None:
        return
    bucket, _, prefix = S3_STORE.partition('/')
    try:
        for n in list(names) + ['meta.json']:
            c.upload_file(str(sd / n), bucket, f'{prefix}/{key[:2]}/{key}/{n}')
        STATS['s3_put'] += 1
    except Exception as error:
        print('WEB_OPT shared store put', key, error, flush=True)
        STATS['s3_err'] += 1


STATS.update(s3_hit=0, s3_miss=0, s3_put=0, s3_err=0)
t0 = time.perf_counter()
man = json.loads((WEB / 'manifest.json').read_text())
rep = {}


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
    if r.returncode:
        raise RuntimeError(' '.join(cmd) + '\n' + r.stderr[-800:])
    return r


def toktx(enc, dst, src):
    """Encode one KTX2. BasisU ETC1S can abort on some images (toktx 4.4.2:
    `early_out_err >= 0` assertion, a 2816x1536 car texture on dev 2026-12-14);
    those are written as UASTC, which the viewer's KTX2Loader also reads."""
    cmd = [TOKTX, '--t2', '--genmipmap', *MIP_FILTER, '--lower_left_maps_to_s0t0']
    try:
        return run([*cmd, *enc, str(dst), str(src)])
    except RuntimeError as error:
        if 'etc1s' not in enc:
            raise
        print('WEB_OPT etc1s failed, UASTC fallback', dst.name, str(error).splitlines()[-1][-160:], flush=True)
        STATS['etc1s_fallback'] = STATS.get('etc1s_fallback', 0) + 1
        return run([*cmd, '--encode', 'uastc', '--uastc_quality', '2', '--zcmp', '18',
                    '--assign_oetf', 'srgb', str(dst), str(src)])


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
USE_LOD = os.environ.get('EB_FURN_LOD', '1') == '1'
if not USE_LOD:
    # Without LODs: one full model and a gltfpack-simplified mobile model. With LODs, glb-lod-optimizer
    # (furn_lod.py) makes every level, so these two would only be unused copies.
    run(GP + ['-i', str(src), '-o', str(WEB / 'furniture_high.opt.glb')])
    run(GP + ['-si', str(MOBILE_RATIO), '-i', str(src), '-o', str(WEB / 'furniture_mobile.glb')])
    for nm in ('furniture_high.opt.glb', 'furniture_mobile.glb'):
        rep[nm] = round((WEB / nm).stat().st_size / 1e6, 1)
else:
    for nm in ('furniture_high.opt.glb', 'furniture_mobile.glb'):
        (WEB / nm).unlink(missing_ok=True)
# LOD0 / LOD1 / LOD2 (furn_lod.py, cut into cells): the same compression, no simplification here, so they keep LOD0's UVs.
LODS = None
LOD_LEVELS = ('lod0', 'lod1', 'lod2')
LOD_PY = Path(__file__).with_name('furn_lod.py')
lods_file = WEB / 'furniture_lods.json'
if USE_LOD and lods_file.exists():
    # the early web_opt already built them from this GLB with these settings
    want = json.loads(run([sys.executable, str(LOD_PY), str(WEB), '--print-settings']).stdout)
    LODS = json.loads(lods_file.read_text())
    if LODS.get('settings') != want or not all(
            LODS.get(l, {}).get('model', '').endswith('.opt.glb') and (WEB / LODS[l]['model']).exists() for l in LOD_LEVELS):
        LODS = None
if USE_LOD and LODS is None:
    r = subprocess.run([sys.executable, str(LOD_PY), str(WEB)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError('furn_lod.py failed\n' + (r.stdout + r.stderr)[-1500:])
    print(r.stdout.strip(), flush=True)
    LODS = json.loads((WEB / 'furniture_lods.json').read_text())
    # glb-lod-optimizer scripts/verify_bake_uv.js: every LOD1 / LOD2 vertex must be a LOD0 vertex with the
    # same position, TEXCOORD_0 and TEXCOORD_1, and every node of LOD0 must be there. A level that fails
    # is not delivered: its slot points to the next finer level (lod2 -> lod1 -> lod0).
    lod_tool = Path(os.environ.get('EB_LOD_TOOL', str(Path.home() / '.local/webopt/glb-lod-optimizer')))
    check = {}
    for lod in ('lod1', 'lod2'):
        if LODS[lod].get('same_as'):
            check[lod] = {'valid': True, 'same_as': LODS[lod]['same_as']}   # LOD0's own file
            continue
        if LODS[lod].get('merged'):
            # furn_far.py: merged far meshes have other nodes and no TEXCOORD_0 by design; furn_lod.py checked
            # that every LOD0 cell belongs to one of them. TEXCOORD_1 is copied from the simplified LOD2 as is.
            check[lod] = {'valid': True, 'merged': True}
            continue
        v = subprocess.run(['node', str(lod_tool / 'scripts/verify_bake_uv.js'), str(WEB / LODS['lod0']['model']),
                            str(WEB / LODS[lod]['model'])], capture_output=True, text=True, cwd=lod_tool)
        try:
            check[lod] = json.loads(v.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            check[lod] = {'valid': False, 'error': (v.stderr or v.stdout)[-600:]}
    fallback = {}
    for lod in LOD_LEVELS:
        if LODS[lod].get('same_as'):
            continue
        raw = WEB / LODS[lod]['model']
        opt = raw.with_name(raw.stem + '.opt.glb')
        run(GP + ['-i', str(raw), '-o', str(opt)])
        raw.unlink()
        LODS[lod]['model'] = opt.name
        LODS[lod]['opt_bytes'] = opt.stat().st_size
        rep[opt.name] = round(opt.stat().st_size / 1e6, 1)
    for lod in LOD_LEVELS:
        if LODS[lod].get('same_as'):
            LODS[lod].update(model=LODS['lod0']['model'], opt_bytes=LODS['lod0']['opt_bytes'])
    for lod, finer in (('lod1', 'lod0'), ('lod2', 'lod1')):
        if not check[lod].get('valid'):
            target = fallback.get(finer, finer)
            fallback[lod] = target
            LODS[lod].update(model=LODS[target]['model'], fallback_to=target)
    if LODS.get('inst'):
        # instanced products (furn_inst.py / furn_lod.py): the same compression per level
        for lod in LOD_LEVELS + ('lod3',):        # lod3: the coarse far level of instanced products
            e = LODS['inst'].get(lod)
            if not e or e['model'].endswith('.opt.glb'):
                continue
            raw = WEB / e['model']
            opt = raw.with_name(raw.stem + '.opt.glb')
            run(GP + ['-i', str(raw), '-o', str(opt)])
            if lod != 'lod0':
                raw.unlink()           # furniture_inst.glb stays: furn_lod.py rebuilds the levels from it
            e['model'] = opt.name
            e['opt_bytes'] = opt.stat().st_size
            rep[opt.name] = round(opt.stat().st_size / 1e6, 1)
    (WEB / 'lod_validation.json').write_text(json.dumps({'checks': check, 'fallback': fallback}, indent=1))
    print('WEB_OPT lod_validation', json.dumps({k: v.get('valid') for k, v in check.items()}), fallback, flush=True)
    (WEB / 'furniture_lods.json').write_text(json.dumps(LODS, indent=1))
rep['source_glb_MB'] = round(src.stat().st_size / 1e6, 1)
print('WEB_OPT geometry', rep, round(time.perf_counter() - t0, 1), 's', flush=True)

# ---- textures: which are colour (sRGB, ETC1S) and which are data (linear, UASTC) ----
kind = {}
alpha_a = set()       # textures whose A channel is the material alpha: must keep RGBA (was dropped to RGB -> glass opaque)
inst_meshes = [m for g in (man.get('furniture_inst') or {}).get('groups', []) for m in g['meshes']]
for e in man['furniture_high']['meshes'] + inst_meshes:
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
    for k in ('normal', 'rome'):
        if e.get(k):
            kind.setdefault(e[k], 'data')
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
    # store layout is what goes to S3 next to the model (projects/_bake-assets/tex/<sha1>/...), so a
    # bake only copies. Lightmaps change every bake and are always encoded.
    key = None
    if kind[rel] not in ('lightmap', 'combined'):
        key = hashlib.sha1(srcp.read_bytes() + (kind[rel] + ENC_VERSION + ('|rgba' if rel in alpha_a else '')).encode()).hexdigest()
        sd = STORE / key[:2] / key
        names = {'full.ktx2': out, 'm.ktx2': mob, 'p' + prev.suffix: prev}
        if not all((sd / n).exists() for n in names):
            s3_get(key, names, sd)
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
        # Change only the lossless wrapper for lightmaps. Material cache keys and UASTC blocks stay the same.
        zstd_level = '3' if kind[rel] in ('lightmap', 'combined') else '18'
        enc = ['--encode', 'uastc', '--uastc_quality', '2', '--zcmp', zstd_level, '--assign_oetf', 'linear']
    toktx(enc, out, tmp)
    if kind[rel] == 'combined':
        mw, mh = Image.open(tmp).size
        k = min(1.0, COMB_MOBILE_PX / max(mw, mh))
        if k < 1.0:
            Image.open(tmp).resize((int(mw * k) // 4 * 4, int(mh * k) // 4 * 4), Image.LANCZOS).save(tmp)
            toktx(enc, mob, tmp)
        elif ENC_FAST:
            shutil.copyfile(out, mob)      # same pixels, same settings: the encoder would write the same file
        else:
            toktx(enc, mob, tmp)
    elif kind[rel] != 'lightmap':
        # mobile: material textures at most 512 px (_m.ktx2), lightmaps stay 1K
        mw, mh = Image.open(tmp).size
        k = min(1.0, 512 / max(mw, mh))
        if k < 1.0:
            m4 = (max(4, int(mw * k) // 4 * 4), max(4, int(mh * k) // 4 * 4))
            Image.open(tmp).resize(m4, Image.LANCZOS).save(tmp)
        if k >= 1.0 and ENC_FAST:
            shutil.copyfile(out, mob)
        else:
            toktx(enc, srcp.with_name(srcp.stem + '_m.ktx2'), tmp)
    tmp.unlink()
    if key:
        sd = STORE / key[:2] / key
        sd.mkdir(parents=True, exist_ok=True)
        for n, src_f in (('full.ktx2', out), ('m.ktx2', mob), ('p' + prev.suffix, prev)):
            shutil.copyfile(src_f, sd / n)
        (sd / 'meta.json').write_text(json.dumps({'kind': kind[rel], 'source': rel, 'size': [w, h], 'enc': ENC_VERSION}))
        s3_put(key, sd, ['full.ktx2', 'm.ktx2', 'p' + prev.suffix])
    return rel, (srcp.stat().st_size, out.stat().st_size, prev.stat().st_size)


done = {}
with cf.ThreadPoolExecutor(JOBS) as ex:
    order = sorted(kind, key=lambda r: -(WEB / r).stat().st_size if (WEB / r).exists() else 0) if ENC_FAST else sorted(kind)
    for rel, r in ex.map(encode, order):
        if r:
            done[rel] = r
tot = lambda i, sel: round(sum(v[i] for k, v in done.items() if sel(k)) / 1e6, 1)
rep['textures'] = {
    'count': len(done),
    'material_src_MB': tot(0, lambda k: not k.startswith('lm/')), 'material_ktx2_MB': tot(1, lambda k: not k.startswith('lm/')),
    'lightmap_src_MB': tot(0, lambda k: k.startswith('lm/')), 'lightmap_ktx2_MB': tot(1, lambda k: k.startswith('lm/')),
    'preview_MB': tot(2, lambda k: True)}
man['delivery'] = {'version': int(time.time()), 'ktx2': sorted(done), 'kinds': {k: kind[k] for k in done}}
if LODS:
    man['delivery']['lods'] = LODS
else:
    man['delivery'].update(high_model='furniture_high.opt.glb', mobile_model='furniture_mobile.glb', mobile_ratio=MOBILE_RATIO)
(WEB / 'manifest.json').write_text(json.dumps(man))
rep['asset_store'] = STATS
rep['seconds'] = round(time.perf_counter() - t0, 1)
print('WEB_OPT', json.dumps(rep), flush=True)
