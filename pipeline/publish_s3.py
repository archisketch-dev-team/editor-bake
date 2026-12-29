"""Publish one finished bake (the web folder of run_pipeline.sh) to S3.

Run: python3 publish_s3.py <run_root> <projectId> <floorplanId> <bakeId> [--bucket B] [--cdn URL] [--dry-run]
     (AWS CLI credentials from the environment / AWS_PROFILE)

Layout: s3://<bucket>/projects/<projectId>/bake/<bakeId>/
  index.html, manifest.json, space.glb, furniture_lod{0,1,2}.opt.glb, lmc/, lm/, tex/, ftex/, lut/ ...
      the viewer's own relative layout, so the viewer opens straight from the CDN
  metadata/files.json          sha256 and bytes of every uploaded file
  metadata/furniture.lods.json triangles, bytes and switch rules per LOD
  metadata/lod_validation.json verify_bake_uv.js result per LOD and the fallback that was applied
  metadata/bake_timing.json    seconds per pipeline stage (logs/steps.tsv)
  status.json                  state of this bake (written last)
s3://<bucket>/projects/<projectId>/bake/latest.json   the newest finished bake of the project (written after status.json)

Order: every asset first, then metadata, then manifest.json, then status.json, then latest.json, so a reader
that finds a manifest or a latest pointer always finds every file it names. Sources that have a KTX2 next to
them (delivery.ktx2) and build-only files are not uploaded."""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from bake_fix_report import bake_fix_report
from bake_progress import read_progress

ap = argparse.ArgumentParser()
ap.add_argument('run_root'); ap.add_argument('project_id'); ap.add_argument('floorplan_id'); ap.add_argument('bake_id')
ap.add_argument('--bucket', default=os.environ.get('EB_S3_BUCKET', 'dev-archisketch-resources'))
ap.add_argument('--cdn', default=os.environ.get('EB_CDN_URL', 'https://dev-resources.archisketch.com'))
ap.add_argument('--dry-run', action='store_true')
ap.add_argument('--no-latest', action='store_true', help='publish this bake ID without changing the project pointer')
a = ap.parse_args()
for name in ('project_id', 'floorplan_id', 'bake_id'):
    value = getattr(a, name)
    if not value or not all(c.isalnum() or c in '-_' for c in value) or len(value) > 64:
        raise SystemExit(f'publish_s3: invalid {name}')   # the ids become S3 key segments

run = Path(a.run_root)
web = run / 'web'
man = json.loads((web / 'manifest.json').read_text())
delivery = man.get('delivery') or {}
if not delivery.get('lods'):
    raise SystemExit('publish_s3: manifest has no delivery.lods (web_opt.py with EB_FURN_LOD=1 not finished)')

skip_sources = set(delivery.get('ktx2') or [])            # the viewer loads <name>.ktx2 / _m.ktx2 / _p.*
SKIP_TOP = {'furniture_high.glb', 'furniture_high.opt.glb', 'furniture_mobile.glb', 'env.jpg',
            'ref_camera_workbench.png', 'furniture_lods.json', 'lod_validation.json',
            'furniture_inst.glb'}   # bake_status / run_info: read by the viewer; instances load delivery.lods.inst (.opt.glb)
SKIP_DIRS = ('plannertest', 'glbtest', 'lm_fast', 'debug_')


def bake_device_report(logs):
    """What the bake ran on, from its logs: the Cycles device type, the GPU, whether hardware ray tracing was on and
    the OptiX init error if any. A bake worker keeps no logs after a success, so this is the only record of whether
    a bake used the GPU (and OptiX or CUDA) on that node."""
    report = {}
    for name in ('bake_space.log', 'bake_furniture.log'):
        path = logs / name
        if not path.is_file():
            continue
        for line in path.read_text(errors='replace').splitlines():
            if line.startswith('DEVICE ') and 'device' not in report:
                try:
                    d = json.loads(line[len('DEVICE '):])
                    report['device'] = {k: d.get(k) for k in ('requested', 'type', 'used', 'available')}
                except ValueError:
                    pass
            elif line.startswith('BAKE_DEVICE ') and 'scene_device' not in report:
                try:
                    d = json.loads(line.split(' ', 2)[2])
                    report['scene_device'] = d.get('scene_device')
                    report['enabled'] = d.get('enabled')
                except (ValueError, IndexError):
                    pass
    for path in sorted(logs.glob('bake_*.blender.log')):
        text = path.read_text(errors='replace')
        if match := re.search(r'Path tracing on: (.+?)\n[^\n]*Hardware Ray-Tracing: (\w+)', text):
            report['path_tracing_on'], report['hardware_rt'] = match.group(1).strip(), match.group(2)
            if match := re.search(r'OptiX initialization failed with error code (\d+)', text):
                report['optix_init_error'] = int(match.group(1))
            break
    return report


def wanted(rel):
    if rel in skip_sources or rel in SKIP_TOP or rel == 'manifest.json':
        return False
    if rel.startswith(SKIP_DIRS) or '_before' in rel or rel.endswith('_ktxsrc.png'):
        return False
    return True


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


files = {}
# Only what the viewer can load: every manifest string that names a file of the web folder, the KTX2 / mobile /
# preview variants of the textures in delivery.kinds, the colour LUTs and the status files. The web folder keeps
# files of earlier runs (renamed textures, sources); those are not uploaded.
named = set()


def collect(value):
    if isinstance(value, dict):
        for k, v in value.items():
            collect(k); collect(v)
    elif isinstance(value, list):
        for v in value:
            collect(v)
    elif isinstance(value, str) and len(value) < 300 and (web / value).is_file():
        named.add(value)


collect(man)
for rel, kind in (delivery.get('kinds') or {}).items():
    stem = rel.rsplit('.', 1)[0]
    named.update({f'{stem}.ktx2', f'{stem}_m.ktx2', f'{stem}_p.jpg' if kind == 'srgb' else f'{stem}_p.png'})
# colour LUTs: the same files for every bake -> one shared copy keyed by their content
lut_files = sorted(p for p in (web / 'lut').rglob('*') if p.is_file())
lut_hash = hashlib.sha256()
for p in lut_files:
    lut_hash.update(p.relative_to(web).as_posix().encode())
    lut_hash.update(p.read_bytes())
lut_key = lut_hash.hexdigest()
named.update({'index.html', 'bake_status.json', 'run_info.json'})
if (web / 'cache_report.json').is_file():
    named.add('cache_report.json')   # shared cache use of this run (pipeline/cache_report.py)
if (web / 'job_timing.json').is_file():
    named.add('job_timing.json')     # seconds per job phase: scene, product LOD, pipeline, viewer extras (tools/bake_project.sh)
if (web / 'scene_info.json').is_file():
    named.add('scene_info.json')     # rooms + main furniture for the viewer room tour (pipeline/scene_info.py)
if (web / 'plan.svg').is_file():
    named.add('plan.svg')            # CAD-style plan for the viewer 도면 tab (pipeline/scene_plan.py)
for rel in sorted(named):
    p = web / rel
    if p.is_file() and wanted(rel):
        files[rel] = p
missing = [l['model'] for l in delivery['lods'].values() if isinstance(l, dict) and 'model' in l and l['model'] not in files]
if 'space.glb' not in files or missing:
    raise SystemExit(f'publish_s3: model files missing {missing or ["space.glb"]}')

# Material textures (finishes, furniture PBR maps) are the same in every bake that uses the material, so they go to
# one content-addressed store, s3://<bucket>/projects/_bake-assets/tex/<h2>/<sha256>/t{.ktx2,_m.ktx2,_p.jpg|_p.png}, and the
# manifest names them by a path relative to the viewer. Lightmaps change with every bake and stay in the bake folder.
# Under projects/: the render IAM user may write projects/* but not a new top-level prefix
# (same reason as projects/_render-cache in dev-k8s render-aws-gpu-l4-dev.yaml).
SHARED_PREFIX = 'projects/_bake-assets/tex'
LUT_PREFIX = 'projects/_bake-assets/lut'
shared, shared_files = {}, {}                 # manifest path -> new path; store key -> {suffix: local file}
for rel, kind in sorted((delivery.get('kinds') or {}).items()):
    if kind not in ('srgb', 'data'):
        continue
    stem = rel.rsplit('.', 1)[0]
    variants = {'.ktx2': f'{stem}.ktx2', '_m.ktx2': f'{stem}_m.ktx2', '_p.jpg' if kind == 'srgb' else '_p.png':
                f'{stem}_p.jpg' if kind == 'srgb' else f'{stem}_p.png'}
    if not all(v in files for v in variants.values()):
        continue                               # incomplete set: keep it in the bake folder as before
    h = hashlib.sha256()
    for suffix in sorted(variants):
        h.update(suffix.encode())
        with open(files[variants[suffix]], 'rb') as f:
            h.update(f.read())
    key = h.hexdigest()
    shared_files[key] = {suffix: files.pop(v) for suffix, v in variants.items()}
    shared[rel] = f'../../../_bake-assets/tex/{key[:2]}/{key}/t.{rel.rsplit(".", 1)[1]}'


def rewrite(value):
    if isinstance(value, dict):
        return {shared.get(k, k): rewrite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rewrite(v) for v in value]
    return shared.get(value, value) if isinstance(value, str) else value


man = rewrite(man)
if lut_files:
    man['lut_base'] = f'../../../_bake-assets/lut/{lut_key}/'

prefix = f'projects/{a.project_id}/bake/{a.bake_id}'
dest = f's3://{a.bucket}/{prefix}'
t0 = time.time()
stage = Path(tempfile.mkdtemp(prefix='publish_', dir=os.environ.get('KIROCREW_SCRATCH') or None))
try:
    meta = {}
    for rel, p in files.items():
        out = stage / 'assets' / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(p.resolve(), out)
        meta[rel] = {'bytes': p.stat().st_size, 'sha256': sha256(p)}
    shared_meta = {}
    for key, variants in shared_files.items():
        for suffix, p in variants.items():
            out = stage / 'shared' / key[:2] / key / f't{suffix}'
            out.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(p.resolve(), out)
        shared_meta[key] = sum(p.stat().st_size for p in variants.values())
    for p in lut_files:
        out = stage / 'lut' / lut_key / p.relative_to(web)
        out.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(p.resolve(), out)
    (stage / 'manifest.json').write_text(json.dumps(man))

    md = stage / 'metadata'
    md.mkdir()
    (md / 'files.json').write_text(json.dumps({'files': meta, 'shared_textures': {
        'prefix': SHARED_PREFIX, 'keys': shared_meta}}, indent=1))
    for src, name in (('furniture_lods.json', 'furniture.lods.json'), ('lod_validation.json', 'lod_validation.json')):
        if (web / src).exists():
            shutil.copyfile(web / src, md / name)
    timing = []
    steps = run / 'logs' / 'steps.tsv'
    if steps.exists():
        for line in steps.read_text().splitlines():
            parts = line.split('\t')
            if len(parts) >= 3:
                timing.append({'stage': parts[0], 'seconds': float(parts[1]), 'result': parts[2]})
    timing_report = {'stages': timing, 'seconds': round(sum(t['seconds'] for t in timing), 1)}
    furniture_log = run / 'logs' / 'bake_furniture.log'
    if furniture_log.is_file():
        phases = {}
        for line in furniture_log.read_text(errors='replace').splitlines():
            if match := re.fullmatch(r'PHASE_END (orient_probe|alpha_bake|combined_bake|open_blend) ([0-9.]+) .*', line):
                name, seconds = match.groups()
                phases[name] = phases.get(name, 0) + float(seconds)
            elif match := re.fullmatch(r'ORIENT_PROBE_TILES (\d+) of (\d+)', line):
                timing_report['orientation_tiles'] = dict(zip(('processed', 'previous'), map(int, match.groups())))
        timing_report['furniture_phases_seconds'] = {name: round(seconds, 2) for name, seconds in phases.items()}
        timing_report['furniture_page_processes'] = len(list((run / 'qa').glob('bake_timing_furniture_page*.json')))
    if device := bake_device_report(run / 'logs'):
        timing_report['device'] = device
    if fixes := bake_fix_report(run / 'logs', web / 'plan.svg'):
        timing_report['fixes'] = fixes
    (md / 'bake_timing.json').write_text(json.dumps(timing_report, indent=1))

    viewer = f'{a.cdn}/{prefix}/index.html'
    status = {'schema': 1, 'state': 'optimized_ready', 'projectId': a.project_id, 'floorplanId': a.floorplan_id,
              'bakeId': a.bake_id, 'viewer': viewer, 'manifest': f'{a.cdn}/{prefix}/manifest.json',
              'lods': {k: {f: v.get(f) for f in ('model', 'triangles', 'opt_bytes', 'fallback_to') if f in v}
                       for k, v in delivery['lods'].items() if isinstance(v, dict) and 'model' in v},
              'files': len(meta), 'bytes': sum(m['bytes'] for m in meta.values()),
              'shared_textures': len(shared_meta), 'shared_bytes': sum(shared_meta.values()), 'published_at': time.time()}
    progress = read_progress(os.environ.get('BAKE_PROGRESS_FILE'))
    if progress:
        progress['finalize'] = {'state': 'done'}
        status['progress'] = progress
    (stage / 'status.json').write_text(json.dumps(status, indent=1))
    latest = {'schema': 1, 'projectId': a.project_id, 'floorplanId': a.floorplan_id, 'bakeId': a.bake_id,
              'viewer': viewer, 'status': f'{a.cdn}/{prefix}/status.json', 'published_at': status['published_at']}
    (stage / 'latest.json').write_text(json.dumps(latest, indent=1))

    def aws(*args):
        cmd = ['aws', 's3', *args, '--only-show-errors']
        if a.dry_run:
            print('DRY', ' '.join(cmd)); return
        subprocess.run(cmd, check=True)

    immutable = ['--cache-control', 'public, max-age=31536000, immutable']   # the bakeId path never changes
    fresh = ['--cache-control', 'no-cache']
    # shared store first; existing keys (same content by construction) are skipped by --size-only
    before = set()
    if shared_meta and not a.dry_run:
        ls = subprocess.run(['aws', 's3', 'ls', '--recursive', f's3://{a.bucket}/{SHARED_PREFIX}/'],
                            capture_output=True, text=True)
        before = {line.split('/')[-2] for line in ls.stdout.splitlines() if line.endswith('/t.ktx2')}
    reused = sum(1 for k in shared_meta if k in before)
    if shared_meta:
        aws('sync', str(stage / 'shared'), f's3://{a.bucket}/{SHARED_PREFIX}', '--size-only', *immutable)
    if lut_files:
        aws('sync', str(stage / 'lut'), f's3://{a.bucket}/{LUT_PREFIX}', '--size-only', *immutable)
    aws('sync', str(stage / 'assets'), dest, '--exclude', 'index.html', *immutable)
    # the viewer of this code version (reads manifest.lut_base and the shared texture paths)
    viewer_html = Path(__file__).resolve().parents[1] / 'web' / 'index.html'
    aws('cp', str(viewer_html), f'{dest}/index.html', '--content-type', 'text/html; charset=utf-8', *fresh)
    aws('sync', str(md), f'{dest}/metadata', '--content-type', 'application/json', *fresh)
    aws('cp', str(stage / 'manifest.json'), f'{dest}/manifest.json', '--content-type', 'application/json', *fresh)
    aws('cp', str(stage / 'status.json'), f'{dest}/status.json', '--content-type', 'application/json', *fresh)
    if not a.no_latest:
        aws('cp', str(stage / 'latest.json'), f's3://{a.bucket}/projects/{a.project_id}/bake/latest.json',
            '--content-type', 'application/json', *fresh)
    seconds = round(time.time() - t0, 1)
    shared_new_mb = round(sum(v for k, v in shared_meta.items() if k not in before) / 1e6, 1)
    print('PUBLISH', json.dumps({'dest': dest, 'viewer': viewer, 'files': len(meta),
                                 'MB': round(status['bytes'] / 1e6, 1), 'shared_textures': len(shared_meta),
                                 'shared_reused': reused, 'shared_new_MB': shared_new_mb, 'seconds': seconds}))
    (run / 'publish.json').write_text(json.dumps({**status, 'upload_seconds': seconds, 'shared_reused': reused,
                                                  'shared_new_MB': shared_new_mb}, indent=1))
finally:
    shutil.rmtree(stage, ignore_errors=True)
