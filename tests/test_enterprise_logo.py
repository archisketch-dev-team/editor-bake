import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import enterprise_logo as el  # noqa: E402

CDN = 'https://dev-resources.archisketch.com'


def fake(monkeypatch, body):
    monkeypatch.setattr(el.urllib.request, 'urlopen', lambda url, timeout=0: io.StringIO(json.dumps(body)))


def run(tmp_path, enterprise='ENT1'):
    (tmp_path / 'manifest.json').write_text('{"a": 1}')
    el.main(['https://api', CDN, enterprise, str(tmp_path)])
    return json.loads((tmp_path / 'manifest.json').read_text())


def test_logo_url_goes_into_manifest(monkeypatch, tmp_path):
    fake(monkeypatch, {'enterprise': {'logoImage': CDN + '/enterprises/ENT1/image/x.png'}})
    assert run(tmp_path) == {'a': 1, 'enterprise_logo': CDN + '/enterprises/ENT1/image/x.png'}


def test_no_enterprise_or_no_logo_or_foreign_host_writes_nothing(monkeypatch, tmp_path):
    fake(monkeypatch, {'enterprise': {'logoImage': CDN + '/x.png'}})
    assert run(tmp_path, '') == {'a': 1}                    # no default enterprise
    fake(monkeypatch, {'enterprise': {}})
    assert run(tmp_path) == {'a': 1}
    fake(monkeypatch, {'enterprise': {'logoImage': 'https://evil.example/x.png'}})
    assert run(tmp_path) == {'a': 1}


def test_api_failure_never_raises(monkeypatch, tmp_path):
    def boom(url, timeout=0):
        raise OSError('down')
    monkeypatch.setattr(el.urllib.request, 'urlopen', boom)
    assert run(tmp_path) == {'a': 1}
