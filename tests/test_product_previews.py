import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import product_previews as pp  # noqa: E402

CDN = 'https://dev-resources.archisketch.com'
INFO = {'version': 2, 'rooms': [{'name': '거실', 'pieces': [{'id': 'A'}, {'id': 'B'}, {'id': 'C'}, {'id': 'A'}]}]}


def fake(monkeypatch, result, seen=None):
    def urlopen(req, timeout=0):
        if seen is not None:
            seen.append(json.loads(req.data))
        return io.StringIO(json.dumps({'result': result}))
    monkeypatch.setattr(pp.urllib.request, 'urlopen', urlopen)


def run(tmp_path, info=INFO):
    (tmp_path / 'scene_info.json').write_text(json.dumps(info))
    pp.main(['https://api', CDN, str(tmp_path)])
    return json.loads((tmp_path / 'scene_info.json').read_text())


def test_main_preview_then_first_upload_image(monkeypatch, tmp_path):
    seen = []
    fake(monkeypatch, [
        {'component': {'id': 'A', 'previewImage': {'url': CDN + '/product/A/preview/A_1.png'}},
         'modeling': {'images': [{'url': CDN + '/product/A/preview/A_0.png'}]}},
        {'component': {'id': 'B', 'previewImage': None}, 'modeling': {'images': [{'url': CDN + '/product/B/preview/B_5.png'}]}},
        {'component': {'id': 'C', 'previewImage': None}, 'modeling': {'images': []}},
    ], seen)
    out = run(tmp_path)
    assert out['previews'] == {'A': CDN + '/product/A/preview/A_1.png', 'B': CDN + '/product/B/preview/B_5.png'}
    assert out['rooms'] == INFO['rooms']
    assert seen == [{'ids': ['A', 'B', 'C'], 'includeDeleted': True}]       # each product once


def test_foreign_host_or_unknown_id_is_dropped(monkeypatch, tmp_path):
    fake(monkeypatch, [{'component': {'id': 'A', 'previewImage': {'url': 'https://evil.example/a.png'}}},
                       {'component': {'id': 'Z', 'previewImage': {'url': CDN + '/z.png'}}}])
    assert 'previews' not in run(tmp_path)


def test_many_products_go_in_chunks(monkeypatch, tmp_path):
    seen = []
    fake(monkeypatch, [], seen)
    run(tmp_path, {'rooms': [{'pieces': [{'id': f'P{i:03d}'} for i in range(120)]}]})
    assert [len(s['ids']) for s in seen] == [50, 50, 20]


def test_api_failure_never_raises(monkeypatch, tmp_path):
    def boom(req, timeout=0):
        raise OSError('down')
    monkeypatch.setattr(pp.urllib.request, 'urlopen', boom)
    assert run(tmp_path) == INFO


def test_schedule_products_from_plan_svg_count_too(monkeypatch, tmp_path):
    seen = []
    fake(monkeypatch, [], seen)
    (tmp_path / 'plan.svg').write_text('<g data-part="cell" data-row="1" data-product="D"></g>'
                                       '<g data-part="cell" data-row="2" data-product=""></g>'
                                       '<g data-part="cell" data-row="3" data-product="A"></g>')
    run(tmp_path)
    assert seen == [{'ids': ['A', 'B', 'C', 'D'], 'includeDeleted': True}]
