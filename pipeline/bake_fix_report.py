"""Record, from a bake's own logs, whether each bake-quality fix ran and what it did.

A bake worker keeps no logs after a success, so this goes into metadata/bake_timing.json ("fixes") next to the
timings. Reading a production bake's result then shows if the ceiling flush, the anisotropic UV re-unwrap and the
plan corner fill took effect, and how much memory the Blender processes peaked at, without the original logs.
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
    if before:
        report['aniso_reunwrap'] = {'models': len(before), 'share_before_mean': round(sum(before) / len(before), 3),
                                    'share_after_mean': round(sum(after) / len(after), 3),
                                    'share_after_max': round(max(after), 3)}
    return report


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
                       ('peak_memory', peak_memory(logs)), ('plan_corner_gaps', plan_corner_gaps(plan_svg))):
        if value or value == 0:
            report[key] = value
    return report
