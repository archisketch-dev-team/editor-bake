import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))

import product_lod_s3 as p  # noqa: E402

GB = 1 << 30


def test_workers_follow_memory_cpu_and_cap(monkeypatch):
    monkeypatch.delenv('EB_LOD_WORKERS', raising=False)
    monkeypatch.delenv('EB_LOD_JOB_GB', raising=False)
    assert p.lod_workers(free=20 * GB, cpus=6) == 3      # cap 3
    assert p.lod_workers(free=9 * GB, cpus=6) == 2       # 9 GB / 4 GB per product
    assert p.lod_workers(free=3 * GB, cpus=6) == 1       # never below 1
    assert p.lod_workers(free=20 * GB, cpus=2) == 1      # half the CPUs
    assert p.lod_workers(free=None, cpus=8) == 1         # unknown memory: one at a time
    monkeypatch.setenv('EB_LOD_WORKERS', '1')
    assert p.lod_workers(free=64 * GB, cpus=16) == 1


def test_runs_at_most_workers_at_a_time_and_keeps_order():
    running, peak, lock = [0], [0], threading.Lock()

    def prepare(product, url):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return {'models': {'LOD0': url}}

    sources = {f'P{i}': f'u{i}' for i in range(8)}
    results = p.prepare_all(sources, prepare, workers=3)
    assert peak[0] <= 3 and peak[0] > 1
    assert list(results) == list(sources)
    assert all('models' in r for r in results.values())


def test_memory_kill_is_retried_alone_other_errors_are_final():
    calls = []

    def prepare(product, url):
        calls.append(product)
        if product == 'BIG' and calls.count('BIG') == 1:
            raise subprocess.CalledProcessError(-signal.SIGKILL, ['blender'], stderr=b'')
        if product == 'BAD':
            raise ValueError('Invalid source GLB')
        return {'models': {}}

    results = p.prepare_all({'A': 'a', 'BIG': 'b', 'BAD': 'c'}, prepare, workers=2)
    assert results['BIG'] == {'models': {}}          # second try, alone
    assert calls.count('BIG') == 2
    assert results['BAD'] == {'error': 'Invalid source GLB'}
    assert calls.count('BAD') == 1
    assert list(results) == ['A', 'BIG', 'BAD']


def test_single_worker_does_not_retry():
    def prepare(product, url):
        raise subprocess.CalledProcessError(137, ['node'], stderr=b'Killed')
    assert p.prepare_all({'A': 'a'}, prepare, workers=1) == {'A': {'error': 'Killed'}}


class _FakeS3:
    """Levels already stored, geometry copies missing; records uploads."""

    def __init__(self, geo_head_code='404', download_error=None):
        self.puts, self.geo_head_code, self.download_error = [], geo_head_code, download_error

    def head_object(self, Bucket, Key):
        if Key.endswith(f'.{p.GEO_STEP}.glb'):
            code = self.geo_head_code(Key) if callable(self.geo_head_code) else self.geo_head_code
            raise p.ClientError({'Error': {'Code': code}, 'ResponseMetadata': {'HTTPStatusCode': int(code)}}, 'HeadObject')
        return {'ETag': '"e"', 'VersionId': 'v'}

    def download_file(self, bucket, key, path):
        if self.download_error:
            raise self.download_error
        Path(path).write_bytes(b'glb')

    def put_object(self, Bucket, Key, Body, **kwargs):
        self.puts.append(Key)


def test_geometry_copy_for_cached_levels_is_best_effort(monkeypatch, tmp_path):
    def run(cmd, **kwargs):
        assert cmd[1].endswith('glb_geo_only.mjs'), cmd   # cached levels are not rebuilt
        if 'lod2.glb' in cmd[2]:
            raise subprocess.CalledProcessError(1, cmd, stderr=b'broken')
        Path(cmd[3]).write_bytes(b'geo')

    monkeypatch.setattr(p.subprocess, 'run', run)
    s3 = _FakeS3()
    url = 'https://resources.archisketch.com/render/a/b.glb'
    out = p.prepare_product(s3, 'bucket', 'P1', url, tmp_path, 'tool', tmp_path)
    assert out['reused'] == list(p.LEVELS)
    assert set(out['models']) == set(p.LEVELS)
    assert set(out['geometry']) == set(p.LEVELS) - {'LOD2'}      # the failed level is dropped, nothing else
    assert all(k.endswith(f'.{p.GEO_STEP}.glb') for k in s3.puts) and len(s3.puts) == len(p.LEVELS) - 1


def test_geometry_copy_s3_errors_never_stop_the_levels(monkeypatch, tmp_path):
    from botocore.exceptions import EndpointConnectionError

    def run(cmd, **kwargs):
        Path(cmd[3]).write_bytes(b'geo')

    monkeypatch.setattr(p.subprocess, 'run', run)
    url = 'https://resources.archisketch.com/render/a/b.glb'
    # HEAD of one copy refused (403): only that level is dropped
    s3 = _FakeS3(geo_head_code=lambda key: '403' if '/LOD1/' in key else '404')
    out = p.prepare_product(s3, 'bucket', 'P1', url, tmp_path, 'tool', tmp_path)
    assert set(out['models']) == set(p.LEVELS) and set(out['geometry']) == set(p.LEVELS) - {'LOD1'}
    # network error while fetching the stored level: no copies, the levels stay
    s3 = _FakeS3(download_error=EndpointConnectionError(endpoint_url='https://s3'))
    out = p.prepare_product(s3, 'bucket', 'P1', url, tmp_path, 'tool', tmp_path)
    assert set(out['models']) == set(p.LEVELS) and out['geometry'] == {} and s3.puts == []


class _EmptyS3(_FakeS3):
    """Nothing stored yet: every level is built."""

    def head_object(self, Bucket, Key):
        if Key.startswith('render/'):
            return {'ETag': '"e"', 'VersionId': 'v'}
        raise p.ClientError({'Error': {'Code': '404'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}, 'HeadObject')


def test_new_levels_run_lod_v2_with_mode_units_and_keep_the_limit(monkeypatch, tmp_path):
    calls, checked = [], []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1].endswith('lod_v2.js'):
            out = Path(cmd[3]); out.write_bytes(b'lod')
            limit = 'topology' if 'lod2.glb' in cmd[3] else None
            out.with_suffix('.json').write_text(json.dumps({'share': 0.3, 'limit': limit,
                                                            'units': {'unit': 'mm', 'source': 'dimensions'}}))
        elif cmd[1].endswith('glb_geo_only.mjs'):
            Path(cmd[3]).write_bytes(b'geo')

    lod0 = tmp_path / 'src.glb'; lod0.write_bytes(b'glb')
    monkeypatch.setattr(p.subprocess, 'run', run)
    monkeypatch.setattr(p, 'stage_source', lambda *a: lod0)
    monkeypatch.setattr(p, 'ensure_uv2', lambda glb, work, optimizer: glb)
    monkeypatch.setattr(p, 'uv2_report', lambda glb, optimizer: {'primitives': 3})
    monkeypatch.setattr(p, 'check_lod_uv2', lambda path, level, expected, optimizer: checked.append(level))
    s3 = _EmptyS3()
    src = {'url': 'https://resources.archisketch.com/render/a/b.glb', 'dimensions': {'width': 600, 'height': 1214, 'depth': 0}}
    out = p.prepare_product(s3, 'bucket', 'P1', src, tmp_path, 'tool', tmp_path)
    lod = [c for c in calls if c[1].endswith('lod_v2.js')]
    assert [Path(c[3]).stem for c in lod] == ['lod1', 'lod2']          # LOD0-LOD2 only
    assert all('--expect-mm=600.0,1214.0' in c for c in lod)          # 0 is not a dimension
    assert {c[4] for c in lod} == {'--mode=bake'}
    assert checked == ['LOD0', 'LOD1', 'LOD2']
    assert out['levels']['LOD2']['limit'] == 'topology' and out['levels']['LOD1']['units'] == 'mm'
    assert set(out['models']) == set(p.LEVELS)


def test_levels_made_at_upload_under_the_modeling_are_copied_to_the_product():
    """The upload worker stores LODs under modelings/<modelingId>/LOD/; a bake of a product using that modeling copies
    them (same source, same version) instead of building them again."""
    from botocore.exceptions import ClientError
    import product_lod_s3 as m

    class S3:
        def __init__(self):
            self.objs, self.copies = {}, []

        def head_object(self, Bucket, Key):
            if Key in self.objs:
                return self.objs[Key]
            raise ClientError({'Error': {'Code': '404'}}, 'HeadObject')

        def copy_object(self, Bucket, Key, CopySource, MetadataDirective):
            self.objs[Key] = dict(self.objs[CopySource['Key']])
            self.copies.append((CopySource['Key'], Key))

    s3 = S3()
    keys = {level: f'modelings/P1/LOD/{level}/v.glb' for level in m.LEVELS}
    for level in m.LEVELS:
        s3.objs[f'modelings/M1/LOD/{level}/v.glb'] = {'ETag': '"x"'}
    s3.objs[f'modelings/M1/LOD/LOD1/v.{m.GEO_STEP}.glb'] = {'ETag': '"g"'}
    copied = m.adopt_modeling_levels(s3, 'bucket', 'P1', 'M1', keys, list(m.LEVELS))
    assert copied == list(m.LEVELS)
    assert all(keys[level] in s3.objs for level in m.LEVELS)
    assert f'modelings/P1/LOD/LOD1/v.{m.GEO_STEP}.glb' in s3.objs
    # nothing under the modeling: nothing copied, the bake builds as before
    assert m.adopt_modeling_levels(S3(), 'bucket', 'P1', 'M1', keys, ['LOD1']) == []


def test_index_is_written_under_the_source_url_hash():
    import product_lod_s3 as m
    puts = {}

    class S3:
        def put_object(self, Bucket, Key, **kw):
            puts[Key] = json.loads(kw['Body'])

    url = 'https://dev-resources.archisketch.com/modelings/M1/RENDER/1/M1.glb'
    keys = {l: f'modelings/M1/LOD/{l}/v.glb' for l in m.LEVELS}
    m.write_index(S3(), 'dev-archisketch-resources', 'M1', url, {'ETag': '"e"'}, 'v', keys,
                  {'LOD1': 's3://dev-archisketch-resources/modelings/M1/LOD/LOD1/v.geo1.glb'})
    name = __import__('hashlib').sha256(url.encode()).hexdigest()[:20]
    idx = puts[f'modelings/M1/LOD/by-source/{name}.json']
    assert idx == puts['modelings/M1/LOD/index.json']
    assert idx['source'] == url and idx['levels']['LOD2'] == 'https://dev-resources.archisketch.com/modelings/M1/LOD/LOD2/v.glb'
    assert idx['textures']['LOD1'] == 'LOD0' and idx['geometry']['LOD1'].endswith('v.geo1.glb')
    assert set(idx['levels']) == {'LOD0', 'LOD1', 'LOD2'}


def test_check_only_never_builds(monkeypatch, tmp_path):
    """A scene bake (--check-only) reuses stored LODs and leaves the missing ones to the LOD server."""
    calls = []
    monkeypatch.setattr(p.subprocess, 'run', lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(p, 'stage_source', lambda *a: calls.append('stage'))
    src = 'https://resources.archisketch.com/render/a/b.glb'
    try:
        p.prepare_product(_EmptyS3(), 'bucket', 'P1', src, tmp_path, 'tool', tmp_path, build=False)
        raise AssertionError('expected NotBuiltHere')
    except p.NotBuiltHere as exc:
        assert 'queued for the LOD server' in str(exc)
    assert calls == []
