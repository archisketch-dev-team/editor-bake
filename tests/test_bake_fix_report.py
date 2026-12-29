import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))

from bake_fix_report import bake_fix_report  # noqa: E402

FURN_UV = ("FURN_UV {i} id Furniture_High 12 {method} 0.5 {detail} 0.0\n")


def write(path, text):
    path.write_text(text)
    return path


def test_reports_every_fix(tmp_path):
    write(tmp_path / 'bake_furniture_setup.blender.log',
          'MEM setup end {"VmHWM": 6.5, "VmRSS": 5.3}\nCEILING_FLUSH lifted faces 72\n'
          'MEM alpha_bake begin {"VmHWM": 12.9, "VmRSS": 6.8}\n')
    write(tmp_path / 'bake_furniture_page0.blender.log', 'CEILING_FLUSH lifted faces 0\nMEM page end {"VmHWM": 9.0}\n')
    write(tmp_path / 'furn_unwrap.log',
          FURN_UV.format(i=0, method='model_cache', detail='{}')
          + FURN_UV.format(i=1, method='own', detail="{'aniso': 0.0}")
          + FURN_UV.format(i=2, method='reunwrap_aniso',
                           detail="{'aniso': 0.9, 'aniso_after': 0.1, 'sec': {'weld': 0.06}}")
          + FURN_UV.format(i=3, method='reunwrap_aniso', detail="{'aniso': 0.7, 'aniso_after': 0.0}"))
    svg = write(tmp_path / 'plan.svg', '<svg><!-- corner_gaps 35 --></svg>')
    report = bake_fix_report(tmp_path, svg)
    assert report['ceiling_flush'] == {'lifted_faces': 72, 'per_log': {'bake_furniture_setup': 72,
                                                                      'bake_furniture_page0': 0}}
    assert report['furniture_uv']['methods'] == {'model_cache': 1, 'own': 1, 'reunwrap_aniso': 2}
    assert report['furniture_uv']['aniso_reunwrap'] == {'models': 2, 'share_before_mean': 0.8,
                                                        'share_after_mean': 0.05, 'share_after_max': 0.1}
    assert report['peak_memory'] == {'vmhwm_gb': 12.9, 'step': 'alpha_bake begin', 'log': 'bake_furniture_setup'}
    assert report['plan_corner_gaps'] == 35


def test_missing_logs_give_empty_report(tmp_path):
    assert bake_fix_report(tmp_path, tmp_path / 'plan.svg') == {}


def test_zero_corner_gaps_is_still_recorded(tmp_path):
    svg = write(tmp_path / 'plan.svg', '<svg><!-- corner_gaps 0 --></svg>')
    assert bake_fix_report(tmp_path, svg) == {'plan_corner_gaps': 0}


def test_unparsable_detail_does_not_break_the_report(tmp_path):
    write(tmp_path / 'furn_unwrap.log', FURN_UV.format(i=0, method='reunwrap_aniso', detail="{'aniso': <bad}"))
    assert bake_fix_report(tmp_path, tmp_path / 'plan.svg') == {
        'furniture_uv': {'models': 1, 'methods': {'reunwrap_aniso': 1}}}


def test_orientation_and_bake_calls(tmp_path):
    logs, qa = tmp_path / 'logs', tmp_path / 'qa'
    logs.mkdir(); qa.mkdir()
    write(logs / 'bake_furniture_setup.blender.log',
          "ORIENT_PROBE_GROUPS 3 faces / shadow casters [(1, 0)]\n"
          "ORIENT {'probe_bake_s': 7.8, 'regions_s': 0.5, 'total_s': 12.3, 'probe_light_paths': 'scene'}\n")
    call = {'sync': 0.1, 'device': 2.0, 'sampling': 0.5, 'tiles_sampling': [0.5]}
    write(qa / 'bake_timing_furniture_setup.json', json.dumps({'phases': [
        {'name': 'orient_probe', 'calls': [call, call], 'wall': 12.0, 'other': 6.0},
        {'name': 'setup', 'calls': [], 'wall': 0.4}]}))
    write(qa / 'bake_timing_furniture_page0.json', json.dumps({'phases': [
        {'name': 'combined_bake', 'calls': [call], 'wall': 60.0, 'other': 12.0}]}))
    write(qa / 'bake_timing_furniture_page2.json', 'not json')
    report = bake_fix_report(logs, tmp_path / 'plan.svg')
    assert report['orientation'] == {'probe_bake_s': 7.8, 'regions_s': 0.5, 'total_s': 12.3,
                                     'probe_light_paths': 'scene', 'groups': 3}
    calls = report['furniture_bake_calls']
    assert calls['orient_probe'] == {'wall': 12.0, 'sync': 0.2, 'device': 4.0, 'sampling': 1.0, 'other': 6.0, 'calls': 2}
    assert calls['combined_bake']['calls'] == 1 and calls['setup']['calls'] == 0
