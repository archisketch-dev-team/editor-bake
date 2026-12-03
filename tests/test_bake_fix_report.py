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
