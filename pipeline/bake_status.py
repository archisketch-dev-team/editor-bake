"""bake_status.json in the web folder: the state contract of docs/async_web_export.md (local).
Run: python3 bake_status.py <web_dir> <state> [--atlas-hash H] [--source DIR] [--error MSG]
  queued | baking | preview_ready | baked_ready | optimized_ready | failed
The file is written to a temp name and renamed (a reader never sees half a file); each call
appends to 'history' so the time from bake start to each state can be read back."""
import argparse, json, os, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('web'); ap.add_argument('state')
ap.add_argument('--atlas-hash'); ap.add_argument('--source'); ap.add_argument('--error')
a = ap.parse_args()
web = Path(a.web)
STATES = ['queued', 'baking', 'preview_ready', 'baked_ready', 'optimized_ready', 'failed']
if a.state not in STATES:
    raise SystemExit(f'unknown state {a.state}')
FILES = {'baked_ready': ['furniture_high.glb', 'space.glb', 'filters.glb', 'manifest.json', 'lmc/*_combined.*.png', 'lmc/*_alpha.*.png'],
         'optimized_ready': ['furniture_high.opt.glb', 'furniture_mobile.glb', 'furniture_lod*.opt.glb',
                             'furniture_lods.json', 'lmc/*.ktx2']}   # LODs on: no high.opt / mobile
p = web / 'bake_status.json'
st = json.loads(p.read_text()) if p.exists() else {'version': 1, 'history': []}
if a.state in ('queued', 'baking') and st.get('state') not in (None, 'queued'):
    st = {'version': 1, 'history': []}         # a new bake starts a new record
now = time.time()
st['state'] = a.state
st['updated_at'] = now
if a.atlas_hash:
    st['atlas_hash'] = a.atlas_hash
if a.state == 'preview_ready':
    st['preview_source'] = a.source            # earlier web result with the same atlas_hash
if a.state in FILES:
    files = {}
    for pat in FILES[a.state]:
        for f in sorted(web.glob(pat)):
            files[str(f.relative_to(web))] = f.stat().st_size
    if not any(k.endswith('.glb') for k in files):
        raise SystemExit(f'{a.state}: no GLB in {web}')
    st.setdefault('files', {})[a.state] = files
if a.error:
    st['error'] = a.error
elif a.state != 'failed':
    st.pop('error', None)                      # a resumed bake that went on: the old failure no longer holds
t0 = st['history'][0]['at'] if st['history'] else now
st['history'].append({'state': a.state, 'at': now, 'since_start_s': round(now - t0, 1)})
tmp = p.with_name('.bake_status.tmp')
tmp.write_text(json.dumps(st, indent=1))
os.replace(tmp, p)
print('BAKE_STATUS', a.state, round(now - t0, 1), 's', flush=True)
