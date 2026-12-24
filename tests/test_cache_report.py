"""pipeline/cache_report.py: the shared-cache record uploaded with a bake (web/cache_report.json)."""
import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / 'pipeline' / 'cache_report.py'


def run(tmp_path, *extra):
    out = tmp_path / 'cache_report.json'
    printed = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / 'none.json'), str(tmp_path / 'furn_out'),
                              str(out), *extra], capture_output=True, text=True, check=True).stdout
    return json.loads(out.read_text()), printed


def test_lod0_shared_answers_are_reported(tmp_path):
    lod0 = tmp_path / 'scene.lod0.blend.json'
    lod0.write_text(json.dumps({'summary': {'meshes': 1215, 'cache_hits': 705, 'budget_cache_hits': 126,
                                            'shared_cache': {'get_hit': 129}}, 'meshes': []}))
    report, printed = run(tmp_path, str(lod0))
    assert report['lod0_cache'] == {'meshes': 1215, 'hits': 705, 'budget_hits': 126, 'shared': {'get_hit': 129}}
    assert 'LOD0 705/1215 meshes + 126 budget reductions cached' in printed


def test_missing_inputs_count_as_empty(tmp_path):
    empty = {'meshes': 0, 'hits': 0, 'budget_hits': 0, 'shared': {}}
    report, _ = run(tmp_path, str(tmp_path / 'missing.json'))
    assert report['lod0_cache'] == empty
    report, _ = run(tmp_path)          # older callers pass three arguments
    assert report['lod0_cache'] == empty
    assert report['model_cache'] == {} and report['placements']['total'] == 0
