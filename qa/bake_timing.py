"""Per-phase timing of a combined_setup.py run (Blender started with --debug-cycles) plus the
GPU / CPU samples of lib/gpu_monitor.sh.
Run: python3 bake_timing.py <bake.log> <monitor.csv> [out.json]
Per phase (PHASE_BEGIN / PHASE_END markers): wall seconds, and for each Cycles bake call in it
  sync      'Total time spent synchronizing data' (Blender -> Cycles scene)
  device    sync line -> first 'System memory statistics after full device sync' (kernels, BVH, upload)
  bvh_to_device_sync  'Using BVH' line -> that device sync (BVH build + upload)
  sampling  sum of 'Rendering in main loop is done in X seconds' (one per UDIM tile)
  other     phase wall - Cycles span (Blender side: image buffers, margin, write-back)
and the VRAM peak (MiB), mean GPU and CPU load over the phase."""
import json, re, sys

log, mon = sys.argv[1:3]
out = sys.argv[3] if len(sys.argv) > 3 else None
TS = re.compile(r'^(?:(\d+):)?(\d+):(\d+\.\d+)\s+cycles\s+\|\s?(.*)$')

phases, cur = [], None
for line in open(log, errors='replace'):
    line = line.rstrip('\n')
    if line.startswith('PHASE_BEGIN '):
        _, name, ep = line.split()[:3]
        cur = {'name': name, 'begin': float(ep), 'calls': [], 'cy': []}
        phases.append(cur)
        continue
    if line.startswith('PHASE_END ') and cur is not None:
        p = line.split(' ', 4)
        cur['wall'], cur['end'] = float(p[2]), float(p[3])
        cur = None
        continue
    m = TS.match(line)
    if m and cur is not None:
        t = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
        cur['cy'].append((t, m.group(4)))

for ph in phases:
    # One bake call = one Cycles session; a UDIM bake renders each tile in its own main loop
    # after the first full device sync (scene + BVH upload happen once per call).
    calls, c = [], None
    for t, msg in ph.pop('cy'):
        if 'Total time spent synchronizing data' in msg:
            c = {'t_sync': t, 'sync': float(msg.rsplit(':', 1)[1]), 'tiles_sampling': []}
            calls.append(c)
        elif c is not None and 'Using BVH' in msg and 't_bvh' not in c:
            c['t_bvh'] = t
        elif c is not None and 'full device sync' in msg and 'device' not in c:
            c['device'] = round(t - c['t_sync'], 2)
            if 't_bvh' in c:
                c['bvh_to_device_sync'] = round(t - c['t_bvh'], 2)
        elif c is not None and 'Rendering in main loop is done in' in msg:
            c['tiles_sampling'].append(round(float(re.search(r'in ([\d.]+) seconds', msg).group(1)), 2))
        elif c is not None and msg.startswith('Path tracing on:'):
            c['device_name'] = msg.split(':', 1)[1].strip()
        if calls:
            ph['_last_t'] = t
            ph.setdefault('_first_t', calls[0]['t_sync'])
    for c in calls:
        c.pop('t_sync', None); c.pop('t_bvh', None)
        c['sync'] = round(c['sync'], 2)
        c['sampling'] = round(sum(c['tiles_sampling']), 1)
    ph['calls'] = calls
    if calls and 'wall' in ph:
        span = ph.pop('_last_t') - ph.pop('_first_t')
        ph['other'] = round(ph['wall'] - span, 1)
    ph.pop('_last_t', None); ph.pop('_first_t', None)

rows = []
for line in open(mon):
    if line.startswith('epoch'):
        continue
    ep, busy, tot, g = line.rstrip('\n').split(',', 3)
    gpus = [tuple(map(float, x.split(':'))) for x in g.split(';') if x.count(':') == 2]
    rows.append((float(ep), int(busy), int(tot), gpus))
for ph in phases:
    if 'end' not in ph:
        continue
    sel = [r for r in rows if ph['begin'] <= r[0] <= ph['end']]
    if len(sel) >= 2:
        ph['cpu_busy_pct'] = round(100 * (sel[-1][1] - sel[0][1]) / max(sel[-1][2] - sel[0][2], 1), 1)
    if sel and sel[0][3]:
        ng = len(sel[0][3])
        ph['vram_peak_mib'] = [max(r[3][i][1] for r in sel if len(r[3]) == ng) for i in range(ng)]
        ph['gpu_util_mean'] = [round(sum(r[3][i][2] for r in sel if len(r[3]) == ng) / len(sel), 1) for i in range(ng)]
    ph.pop('begin'); ph.pop('end')
res = {'phases': phases,
       'vram_min_mib_run': [min(r[3][i][1] for r in rows if len(r[3]) > i) for i in range(len(rows[0][3]))] if rows and rows[0][3] else None,
       'vram_peak_mib_run': [max(r[3][i][1] for r in rows if len(r[3]) > i) for i in range(len(rows[0][3]))] if rows and rows[0][3] else None}
print('BAKE_TIMING', json.dumps(res), flush=True)
if out:
    json.dump(res, open(out, 'w'), indent=1)
