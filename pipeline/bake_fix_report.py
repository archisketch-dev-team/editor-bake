"""Record, from a bake's own logs, whether each bake-quality fix ran and what it did.

A bake worker keeps no logs after a success, so this goes into metadata/bake_timing.json ("fixes") next to the
timings. Reading a production bake's result then shows if the ceiling flush, the anisotropic UV re-unwrap and the
plan corner fill took effect, and how much memory the Blender processes peaked at, without the original logs.
It also keeps where the furniture bake phases spent their time (Cycles sync / device / sampling per phase, and the
inside-out probe's groups), so a slow production phase can be traced without its logs.
"""
import ast
import json
import re
from pathlib import Path


def ceiling_flush(logs):
    """Faces the ceiling flush lifted off the room shell, per Blender log (the setup step does the lifting)."""
    lifted = {}
    for path in sorted(logs.glob('bake_*.blender.log')):
        for match in re.finditer(r'^CEILING_FLUSH lifted faces (\d+)$', path.read_text(errors='replace'), re.M):
            name = path.name.removesuffix('.blender.log')
            lifted[name] = lifted.get(name, 0) + int(match.group(1))
    return {'lifted_faces': sum(lifted.values()), 'per_log': lifted} if lifted else {}


def furniture_uv(logs):
    """How each furniture model got its lightmap UV, and how the anisotropy re-unwrap changed the stretched ones."""
    path = logs / 'furn_unwrap.log'
    if not path.is_file():
        return {}
    methods, before, after = {}, [], []
    for line in path.read_text(errors='replace').splitlines():
        if not line.startswith('FURN_UV '):
            continue
        fields = line.split(None, 7)
        if len(fields) < 8:
            continue
        methods[fields[5]] = methods.get(fields[5], 0) + 1
        if fields[5] == 'reunwrap_aniso':
            try:
                detail = ast.literal_eval(fields[7][:fields[7].rfind('}') + 1])
            except (ValueError, SyntaxError):
                continue
            if isinstance(detail.get('aniso'), (int, float)) and isinstance(detail.get('aniso_after'), (int, float)):
                before.append(detail['aniso'])
                after.append(detail['aniso_after'])
    if not methods:
        return {}
    report = {'models': sum(methods.values()), 'methods': dict(sorted(methods.items()))}
    report.update(unwrap_timing(path))
    if before:
        report['aniso_reunwrap'] = {'models': len(before), 'share_before_mean': round(sum(before) / len(before), 3),
                                    'share_after_mean': round(sum(after) / len(after), 3),
                                    'share_after_max': round(max(after), 3)}
    return report


def unwrap_timing(path, top=10):
    """Where furn_unwrap spent its time (furn_lm.py FURN_T per source, FURN_LM per phase): seconds per step summed
    over all sources, sources per model-cache state (memory / local / s3 / miss), and the slowest sources."""
    rows, phases = [], {}
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('FURN_T '):
            try:
                rows.append(json.loads(line[7:]))
            except ValueError:
                continue
        elif line.startswith('FURN_LM '):
            parts = line.split()
            if len(parts) == 3:
                try:
                    phases[parts[1]] = float(parts[2])
                except ValueError:
                    pass
    if not rows:
        return {'phases_at_s': phases} if phases else {}
    steps = {}
    for row in rows:
        for key in ('eval', 'key', 'load', 's3', 'prepare', 'uv', 'total'):
            if isinstance(row.get(key), (int, float)):
                steps[key] = steps.get(key, 0.0) + row[key]
    cache = {}
    for row in rows:
        state = row.get('cache', 'none')
        entry = cache.setdefault(state, {'sources': 0, 'seconds': 0.0})
        entry['sources'] += 1
        entry['seconds'] += row.get('total') or 0
    slow = sorted(rows, key=lambda r: -(r.get('total') or 0))[:top]
    return {'phases_at_s': phases,
            'step_seconds': {k: round(v, 1) for k, v in steps.items()},
            'cache': {k: {'sources': v['sources'], 'seconds': round(v['seconds'], 1)} for k, v in sorted(cache.items())},
            'slowest': [{k: r.get(k) for k in ('name', 'faces', 'how', 'cache', 'total', 'load', 's3', 'prepare',
                                                'prepare_steps') if k in r} for r in slow]}


_GLIM_MARKS = (            # (phase, line that ends it): seconds between consecutive marks
    ('vulkan_init', r'Vulkan Initialized'),
    ('input', r'입력 준비 끝'),
    ('seams', r'Found \d+ Seams'),
    ('bvh_texels', r'Created \d+ texels for baking'),
    ('direct_emission', r'Baking \d+ Direct Lights'),
    ('direct_lights', r'Baking \d+ Area Lights'),
    ('area_lights', r'Baking \d+ Mixed Lights'),
    ('bounces', r'Loading OIDN'),
    ('oidn_load', r'Open Image Denoise .* loaded'),
)


def glim(logs):
    """GLIM run (logs/glim_bake.out, glim_probe.out, bake_glim.gpu.csv, glim_host.txt): the Vulkan device it chose and
    whether ray query was there, the OIDN device, seconds per phase from the log's own clock, the per-lightmap
    post-processing (decompact / denoise / seams / fill / save, the 'Benchmarks' line), GPU memory and load, and the
    host (CPU quota, GPU clocks). A slow production bake can then be told apart: CPU Vulkan (llvmpipe), CPU OIDN,
    a GPU that sat idle, or the per-sheet post-processing."""
    out = {}
    path = logs / 'glim_bake.out'
    if path.is_file():
        stamp = re.compile(r'^\[\s*([0-9.]+)\]\s*(.*)$')
        marks, last, first_lm, bench, devices = {}, 0.0, None, '', []
        for line in path.read_text(errors='replace').splitlines():
            m = stamp.match(line)
            if not m:
                continue
            t, text = float(m.group(1)), m.group(2)
            last = t
            if text.startswith('Found Vulkan Device'):
                devices.append(text.split(':', 1)[1].strip())
            elif text.startswith('Using Vulkan Device'):
                out['device'] = text.split(':', 1)[1].strip()
            elif 'ray_query' in text or 'ray query' in text.lower():
                out['ray_query'] = text
            elif text.startswith('Open Image Denoise'):
                out['oidn'] = text
            elif text.startswith('입력 준비 끝'):
                out['input'] = text
            elif text.startswith('Created') and 'texels for baking' in text:
                out['texels'] = text
            elif text.startswith('Processing Lightmap') and first_lm is None:
                first_lm = t
            elif text.startswith('Benchmarks:'):
                bench = text
            for name, pat in _GLIM_MARKS:
                if name not in marks and re.search(pat, text):
                    marks[name] = t
        out['devices'] = devices
        prev, phases = 0.0, {}
        for name, _ in _GLIM_MARKS:
            if name in marks:
                phases[name] = round(marks[name] - prev, 2)
                prev = marks[name]
        if first_lm is not None:
            phases['until_lightmaps'] = round(first_lm - prev, 2)
            phases['lightmaps'] = round(last - first_lm, 2)
        phases['log_total'] = round(last, 2)
        out['phases_s'] = phases
        if bench:
            sums = {}
            for name, sec in re.findall(r'\("([^"]+)",\s*([0-9.eE-]+)\)', bench):
                sums[name] = sums.get(name, 0.0) + float(sec)
            out['benchmarks_s'] = {k: round(v, 2) for k, v in sorted(sums.items(), key=lambda kv: -kv[1])}
    probe = logs / 'glim_probe.out'
    if probe.is_file():
        text = probe.read_text(errors='replace')
        used = re.search(r'Using Vulkan Device: (.*)', text)
        oidn = re.search(r'Open Image Denoise .* loaded with device (\S+)', text)
        out['probe'] = {'device': used.group(1).strip() if used else None, 'oidn': oidn.group(1) if oidn else None,
                        'ray_query': 'VK_KHR_ray_query supported' in text}
    csv = logs / 'bake_glim.gpu.csv'
    if csv.is_file():
        mem, util, t = [], [], []
        for line in csv.read_text(errors='replace').splitlines()[1:]:
            parts = line.split(',')
            if len(parts) < 4:
                continue
            for g in parts[3].split(';'):
                f = g.split(':')
                if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                    mem.append(int(f[1])); util.append(int(f[2]))
            try:
                t.append(float(parts[0]))
            except ValueError:
                pass
        if util:
            out['gpu'] = {'samples': len(util), 'seconds': round(t[-1] - t[0], 1) if len(t) > 1 else 0,
                          'vram_peak_mib': max(mem), 'util_mean': round(sum(util) / len(util), 1),
                          'util_busy_share': round(sum(1 for u in util if u >= 50) / len(util), 3)}
    host = logs / 'glim_host.txt'
    if host.is_file():
        out['host'] = host.read_text(errors='replace').strip().splitlines()[:12]
    return out


def peak_memory(logs):
    """The highest resident-memory peak (VmHWM, GB) any Blender process logged, and where it happened."""
    peak = {}
    for path in sorted(logs.glob('bake_*.blender.log')):
        for match in re.finditer(r'^MEM (\S+) (\S+) (\{.*\})$', path.read_text(errors='replace'), re.M):
            try:
                value = json.loads(match.group(3)).get('VmHWM')
            except ValueError:
                continue
            if isinstance(value, (int, float)) and value > peak.get('vmhwm_gb', 0):
                peak = {'vmhwm_gb': value, 'step': f'{match.group(1)} {match.group(2)}',
                        'log': path.name.removesuffix('.blender.log')}
    return peak


def orientation(logs):
    """The inside-out probe (orient_probe.py): spatial groups, its own Cycles bake seconds, region vote and total."""
    for path in sorted(logs.glob('bake_*.blender.log')):
        text = path.read_text(errors='replace')
        info = re.search(r'^ORIENT (\{.*\})$', text, re.M)
        if not info:
            continue
        try:
            report = ast.literal_eval(info.group(1))
        except (ValueError, SyntaxError):
            return {}
        groups = re.search(r'^ORIENT_PROBE_GROUPS (\d+) ', text, re.M)
        if groups:
            report['groups'] = int(groups.group(1))
        return report
    return {}


def bake_calls(qa):
    """Per furniture bake phase, over the setup and page processes (qa/bake_timing_furniture_*.json): wall seconds,
    Cycles bake calls and their scene sync, BVH / device upload and sampling seconds, and the rest of the phase
    (mesh copies, image files, Python) as other. Tells where a slow phase such as orient_probe spends its time."""
    out = {}
    for path in sorted(qa.glob('bake_timing_furniture_*.json')):
        try:
            phases = json.loads(path.read_text()).get('phases') or []
        except (OSError, ValueError):
            continue
        for phase in phases:
            sums = out.setdefault(phase.get('name', '?'), dict.fromkeys(('wall', 'sync', 'device', 'sampling', 'other'), 0.0))
            sums['calls'] = sums.get('calls', 0) + len(phase.get('calls') or [])
            sums['wall'] += phase.get('wall') or 0
            sums['other'] += phase.get('other') or 0
            for call in phase.get('calls') or []:
                for key in ('sync', 'device', 'sampling'):
                    sums[key] += call.get(key) or 0
    return {name: {k: round(v, 1) if isinstance(v, float) else v for k, v in sums.items()} for name, sums in out.items()}


def plan_corner_gaps(plan_svg):
    """Wall-corner gaps filled in the CAD plan (the white triangles); scene_plan.py leaves a comment in plan.svg."""
    if plan_svg.is_file():
        match = re.search(r'<!-- corner_gaps (\d+) -->', plan_svg.read_text(errors='replace'))
        if match:
            return int(match.group(1))
    return None


def bake_fix_report(logs, plan_svg):
    report = {}
    for key, value in (('ceiling_flush', ceiling_flush(logs)), ('furniture_uv', furniture_uv(logs)),
                       ('peak_memory', peak_memory(logs)), ('plan_corner_gaps', plan_corner_gaps(plan_svg)),
                       ('orientation', orientation(logs)), ('furniture_bake_calls', bake_calls(logs.parent / 'qa')),
                       ('glim', glim(logs))):
        if value or value == 0:
            report[key] = value
    return report
