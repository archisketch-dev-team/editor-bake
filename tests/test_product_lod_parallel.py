import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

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


EDITOR = 'https://resources.archisketch.com/product/P1/1/3d-KTX2-1/P1.gltf'


class _EditorS3(_FakeS3):
    """Render levels stored, an editor glTF with one buffer and a KTX2 texture; records puts with their bodies."""

    def __init__(self, marker=None):
        super().__init__()
        self.marker, self.bodies, self.downloads = marker, {}, []

    def head_object(self, Bucket, Key):
        if '/LOD/editor/' in Key and self.marker is None:
            raise p.ClientError({'Error': {'Code': '404'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}, 'HeadObject')
        return super().head_object(Bucket, Key)

    def get_object(self, Bucket, Key, **kw):
        import io
        if '/LOD/editor/' in Key:
            return {'Body': io.BytesIO(json.dumps(self.marker).encode())}
        if Key.endswith('.gltf'):
            doc = {'asset': {'version': '2.0'}, 'buffers': [{'uri': 'P1.bin', 'byteLength': 3}],
                   'images': [{'uri': 'wood.ktx2'}], 'textures': [{'extensions': {'KHR_texture_basisu': {'source': 0}}}],
                   'materials': [{'name': 'Wood', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}],
                   'extensionsUsed': ['KHR_draco_mesh_compression', 'KHR_texture_basisu']}
            return {'Body': io.BytesIO(json.dumps(doc).encode())}
        raise p.ClientError({'Error': {'Code': 'NoSuchKey'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}, 'GetObject')

    def download_file(self, bucket, key, path):
        self.downloads.append(key)
        Path(path).write_bytes(b'bin')

    def put_object(self, Bucket, Key, Body, **kwargs):
        self.puts.append(Key)
        self.bodies[Key] = Body if isinstance(Body, bytes) else b''


def _editor_tools(shares, calls):
    def run(cmd, **kwargs):
        calls.append(cmd)
        out = Path(cmd[3])
        out.write_bytes(b'glb')
        if cmd[1].endswith('lod_v2.js'):
            level = out.stem.upper()
            out.with_suffix('.json').write_text(json.dumps({'share': shares[level]}))
    return run


def test_editor_levels_are_made_from_the_editor_model(monkeypatch, tmp_path):
    """prod 2026-12-18 (a white cabinet): the editor's geometry levels come from editorAsset, not the render model."""
    calls = []
    monkeypatch.setattr(p.subprocess, 'run', _editor_tools({'LOD1': 0.4, 'LOD2': 0.9}, calls))
    s3 = _EditorS3()
    src = {'url': 'https://resources.archisketch.com/render/a/b.glb', 'editorAsset': EDITOR}
    out = p.prepare_product(s3, 'archisketch-resources', 'P1', src, tmp_path, 'tool', tmp_path)
    # the editor model (its buffer, not its KTX2 texture) is read, decimated with --mode=editor
    assert s3.downloads == ['product/P1/1/3d-KTX2-1/P1.bin']
    lod = [c for c in calls if c[1].endswith('lod_v2.js')]
    assert len(lod) == 2 and all('--mode=editor' in c for c in lod)
    assert not any(f'.{p.GEO_STEP}.glb' in k for k in s3.puts)          # no copy of the render levels
    # LOD2 kept 90% of the triangles: not stored; LOD1 is
    assert set(out['geometry']) == {'LOD1'} and out['geometry']['LOD1'].endswith(f'.{p.EDITOR_GEO_STEP}.glb')
    marker = next(k for k in s3.puts if '/LOD/editor/' in k)
    assert json.loads(s3.bodies[marker])['levels']['LOD2'] is None
    index = json.loads(s3.bodies['modelings/P1/LOD/index.json'])
    assert index['geometrySource'] == EDITOR and index['bindBy'][0] == 'materialName'
    assert set(index['geometry']) == {'LOD1'}


def test_editor_levels_are_made_once_per_editor_model(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(p.subprocess, 'run', _editor_tools({}, calls))
    s3 = _EditorS3(marker={'levels': {'LOD1': 'modelings/P1/LOD/LOD1/v.ed1.glb', 'LOD2': None}})
    src = {'url': 'https://resources.archisketch.com/render/a/b.glb', 'editorAsset': EDITOR}
    out = p.prepare_product(s3, 'archisketch-resources', 'P1', src, tmp_path, 'tool', tmp_path)
    assert calls == [] and out['geometry'] == {'LOD1': 's3://archisketch-resources/modelings/P1/LOD/LOD1/v.ed1.glb'}


def test_editor_model_failure_leaves_no_editor_levels(monkeypatch, tmp_path):
    def run(cmd, **kwargs):
        raise subprocess.CalledProcessError(1, cmd, stderr=b'draco')
    monkeypatch.setattr(p.subprocess, 'run', run)
    s3 = _EditorS3()
    src = {'url': 'https://resources.archisketch.com/render/a/b.glb', 'editorAsset': EDITOR}
    out = p.prepare_product(s3, 'archisketch-resources', 'P1', src, tmp_path, 'tool', tmp_path)
    assert out['geometry'] == {} and not any('/LOD/editor/' in k for k in s3.puts)
    # the index still says which editor model it is for: the editor then draws its own model, not a render level
    assert json.loads(s3.bodies['modelings/P1/LOD/index.json'])['geometrySource'] == EDITOR


def test_strip_textures_keeps_material_names_and_values():
    doc = {'images': [{}], 'textures': [{}], 'samplers': [{}],
           'materials': [{'name': 'Wood', 'normalTexture': {'index': 0},
                          'extras': {'colorImage': {'url': 'data:image/png;base64,AAAA'}},
                          'extensions': {'KHR_materials_transmission': {'transmissionTexture': {'index': 0}}},
                          'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'roughnessFactor': 0.4}}],
           'extensionsUsed': ['KHR_draco_mesh_compression', 'KHR_texture_basisu', 'KHR_materials_transmission'],
           'extensionsRequired': ['KHR_texture_basisu']}
    out = p.strip_textures(doc)
    assert out['materials'] == [{'name': 'Wood', 'pbrMetallicRoughness': {'roughnessFactor': 0.4}}]
    assert out['extensionsUsed'] == ['KHR_draco_mesh_compression'] and 'extensionsRequired' not in out
    assert not {'images', 'textures', 'samplers'} & set(out)


def test_a_scene_bake_keeps_the_editor_levels_of_the_index(monkeypatch, tmp_path):
    """The bake's sources have no editorAsset: it must not replace the LOD server's editor levels by render copies."""
    import io
    calls = []
    monkeypatch.setattr(p.subprocess, 'run', lambda cmd, **kw: calls.append(cmd))
    s3 = _FakeS3()
    url = 'https://resources.archisketch.com/render/a/b.glb'
    index = {'geometrySource': EDITOR, 'geometry': {'LOD1': 'https://resources.archisketch.com/modelings/P1/LOD/LOD1/v.ed1.glb'}}
    index['triangles'] = 249978
    stored = f'modelings/P1/LOD/by-source/{p.source_index_name(url)}'
    s3.get_object = lambda Bucket, Key, **kw: {'Body': io.BytesIO(json.dumps(index).encode() if Key == stored else b'')}
    written = {}
    s3.put_object = lambda Bucket, Key, Body, **kw: written.__setitem__(Key, json.loads(Body))
    out = p.prepare_product(s3, 'archisketch-resources', 'P1', url, tmp_path, 'tool', tmp_path, build=False)
    assert calls == [] and out['geometry'] == {'LOD1': 's3://archisketch-resources/modelings/P1/LOD/LOD1/v.ed1.glb'}
    assert written['modelings/P1/LOD/index.json']['geometrySource'] == EDITOR
    assert written['modelings/P1/LOD/index.json']['triangles'] == 249978


def test_uv2_step_tells_blender_the_texture_size_is_nominal(monkeypatch, tmp_path):
    """auto_chart lets the margin give way only then: without the flag a model of 55,850 charts never finished packing."""
    reports = iter([{'primitives': 1, 'missing': 1, 'outOfRange': 0},
                    {'primitives': 1, 'missing': 0, 'outOfRange': 0}])
    envs = []
    monkeypatch.setenv('EB_BLENDER', 'blender')
    monkeypatch.setattr(p, 'uv2_report', lambda glb, optimizer: next(reports))
    monkeypatch.setattr(p.subprocess, 'run', lambda cmd, env=None, **kw: envs.append((cmd[0], env)))
    p.ensure_uv2(tmp_path / 'in.glb', tmp_path, tmp_path)
    assert [env['EB_UV_NOMINAL_TEX'] for cmd, env in envs if cmd == 'blender'] == ['1']


OLD_UV2_FAILURE = '''Traceback (most recent call last):
  File "/app/third_party/editor-bake/pipeline/product_uv2.py", line 105, in <module>
    main()
    ~~~~^^'''


class _FailedS3(_EmptyS3):
    def __init__(self, error):
        super().__init__()
        self.error = error

    def head_object(self, Bucket, Key):
        if '/LOD/failed/' in Key:
            return {'ETag': '"f"'}
        return super().head_object(Bucket, Key)

    def get_object(self, Bucket, Key, **kw):
        import io
        return {'Body': io.BytesIO(json.dumps({'error': self.error}).encode())}


def test_a_stored_failure_is_final_except_the_fixed_missing_uv_one():
    key = 'modelings/P1/LOD/failed/v.json'
    assert not p.known_failure(_EmptyS3(), 'bucket', key)
    assert not p.known_failure(_FailedS3(OLD_UV2_FAILURE), 'bucket', key)
    # what a worker with this fix stores for any other Blender error, and what the LOD tool stores
    assert p.known_failure(_FailedS3('    main()\n    ~~~~^^\nRuntimeError: out of space'), 'bucket', key)
    assert p.known_failure(_FailedS3('precheck: no triangles'), 'bucket', key)
    assert p.known_failure(_FailedS3(None), 'bucket', key)


def test_a_python_error_is_described_by_its_last_lines():
    trace = OLD_UV2_FAILURE + '\n  File "product_uv2.py", line 71, in main\n    uv2 = mesh.uv_layers[1].name\nIndexError: out of range'
    assert p.describe(subprocess.CalledProcessError(1, ['blender'], stderr=trace.encode())).endswith('IndexError: out of range')
    assert p.describe(subprocess.CalledProcessError(1, ['node'], stderr=b'a\nb\nc\nd\ne')) == 'a\nb\nc\nd'


def test_a_same_output_revision_keeps_the_stored_lod0(monkeypatch, tmp_path):
    """product_uv2.py is part of the LOD0 name: a fix for models that only failed must not make every LOD0 again."""
    import hashlib
    monkeypatch.setattr(p, 'HERE', tmp_path)
    monkeypatch.setattr(p, 'SAME_LOD0', {hashlib.sha256(b'fixed').hexdigest(): hashlib.sha256(b'old').hexdigest()})

    def version(content):
        (tmp_path / 'product_uv2.py').write_bytes(content)
        return p.lod0_tool_version(tmp_path)

    assert version(b'fixed') == version(b'old')
    assert version(b'other') != version(b'old')


HEAVY_URL = 'https://resources.archisketch.com/modelings/M1/RENDER/17/M1.gltf'
HEAVY_EDITOR = 'https://resources.archisketch.com/modelings/M1/EDITOR/17/M1.gltf'


class _HeavyS3(_EditorS3):
    """Render levels stored; the render and editor glTF have `triangles` triangles in two meshes."""

    def __init__(self, triangles, copied=False):
        super().__init__()
        self.triangles, self.copied = triangles, copied

    def head_object(self, Bucket, Key):
        if '/LOD/RENDER0/' in Key and not self.copied:
            raise p.ClientError({'Error': {'Code': '404'}, 'ResponseMetadata': {'HTTPStatusCode': 404}}, 'HeadObject')
        return super().head_object(Bucket, Key)

    def get_object(self, Bucket, Key, **kw):
        import io
        if not Key.endswith('.gltf'):
            return super().get_object(Bucket, Key, **kw)
        half = self.triangles // 2
        doc = {'asset': {'version': '2.0'},
               'accessors': [{'count': half * 3}, {'count': (self.triangles - half) * 3}, {'count': 9}],
               'meshes': [{'primitives': [{'attributes': {'POSITION': 2}, 'indices': 0}]},
                          {'primitives': [{'attributes': {'POSITION': 1}},                       # no indices
                                          {'attributes': {'POSITION': 1}, 'mode': 1}]}]}         # lines do not count
        return {'Body': io.BytesIO(json.dumps(doc).encode())}


def _heavy_tools(share, calls, fail=None, forced=None, decimated=None, same=True):
    def run(cmd, **kwargs):
        calls.append(cmd)
        if _script(cmd, 'glb_decimate.py'):
            if decimated is None:
                return subprocess.CompletedProcess(cmd, 0, b'')
            Path(cmd[-2]).write_bytes(b'decimated')
            return subprocess.CompletedProcess(cmd, 0, b'DECIMATED %d\n' % decimated)
        if _script(cmd, 'heavy_check.py'):
            return subprocess.CompletedProcess(cmd, 0, b'CHECK {"ok": %s}\n' % (b'true' if same else b'false'))
        if fail and cmd[1].endswith('lod_v2.js') and Path(cmd[3]).stem == fail[0]:
            raise subprocess.CalledProcessError(fail[1], cmd, stderr=b'no')
        if cmd[1].endswith('glb_force_lod0.mjs') and not forced:
            raise subprocess.CalledProcessError(3, cmd, stderr=b'the UV is an atlas')
        if cmd[1].endswith('glb_force_lod0.mjs'):
            Path(cmd[3]).write_bytes(b'forced')
            Path(cmd[3]).with_suffix('.json').write_text(
                json.dumps({'share': forced / 249978, 'before': 249978, 'after': forced, 'limit': None}))
        elif cmd[1].endswith('lod_v2.js'):
            Path(cmd[3]).write_bytes(b'glb')
            Path(cmd[3]).with_suffix('.json').write_text(
                json.dumps({'share': share, 'before': 240000, 'after': int(240000 * share), 'limit': None}))
        elif cmd[1].endswith('glb_geo_only.mjs'):
            Path(cmd[3]).write_bytes(b'geo')
    return run


def _script(cmd, name):
    return any(str(part).endswith(name) for part in cmd)


def _prepare_heavy(monkeypatch, tmp_path, s3, share=0.4, fail=None, forced=None, reducible=False, **tools):
    calls = []
    monkeypatch.setenv('EB_BLENDER', 'blender')
    monkeypatch.setattr(p, 'shape_reducible', lambda *a: reducible)
    monkeypatch.setattr(p.subprocess, 'run', _heavy_tools(share, calls, fail, forced, **tools))
    monkeypatch.setattr(p, 'stage_source', lambda *a: tmp_path / 'source.glb')
    out = p.prepare_product(s3, 'archisketch-resources', 'P1', {'url': HEAVY_URL, 'editorAsset': HEAVY_EDITOR},
                            tmp_path, 'tool', tmp_path)
    return out, calls, json.loads(s3.bodies['modelings/P1/LOD/index.json'])


def test_a_heavy_model_gets_a_reduced_lod0_for_the_renderer_and_the_editor(monkeypatch, tmp_path):
    s3 = _HeavyS3(p.HEAVY_TRIANGLES)
    out, calls, index = _prepare_heavy(monkeypatch, tmp_path, s3)
    copy = p.render_copy_key(HEAVY_URL, '"e"')
    assert copy.startswith('modelings/M1/LOD/RENDER0/') and copy.endswith('/M1.glb') and copy in s3.puts
    lod0 = [c for c in calls if c[1].endswith('lod_v2.js') and Path(c[3]).stem in ('heavy0', 'lod0')]
    assert len(lod0) == 2
    for cmd in lod0:   # half of 200,000, within 1 mm, no part dropped
        assert '--ratio=0.5000' in cmd and '--error-mm=1' in cmd and not any('--drop' in c for c in cmd)
    assert any('--codec=none' in c for c in lod0)      # Blender reads the render copy
    assert set(out['geometry']) == {'LOD0', 'LOD1', 'LOD2'} and set(index['geometry']) == set(out['geometry'])
    assert index['triangles'] == p.HEAVY_TRIANGLES and index['heavyStep'] == p.HEAVY_FORCE
    # made once per source
    again = _HeavyS3(p.HEAVY_TRIANGLES, copied=True)
    _, calls, _ = _prepare_heavy(monkeypatch, tmp_path, again)
    assert copy not in again.puts and not any(Path(c[3]).stem == 'heavy0' for c in calls)


def test_a_model_below_the_limit_keeps_its_uploaded_lod0(monkeypatch, tmp_path):
    s3 = _HeavyS3(p.HEAVY_TRIANGLES - 2)
    out, calls, index = _prepare_heavy(monkeypatch, tmp_path, s3)
    assert set(out['geometry']) == {'LOD1', 'LOD2'}              # the editor keeps its model under 200,000
    assert index['triangles'] == p.HEAVY_TRIANGLES - 2 and 'heavyStep' not in index
    assert any('/RENDER0/' in k for k in s3.puts)                # the renderer's copy starts at 101,000
    s3 = _HeavyS3(p.RENDER_HEAVY_TRIANGLES - 2)
    _prepare_heavy(monkeypatch, tmp_path, s3)
    assert not any('/RENDER0/' in k for k in s3.puts)


def test_a_render_copy_that_draws_differently_is_not_stored(monkeypatch, tmp_path):
    s3 = _HeavyS3(249978)
    _, calls, index = _prepare_heavy(monkeypatch, tmp_path, s3, same=False)
    assert any(_script(c, 'heavy_check.py') for c in calls)
    assert not any('/RENDER0/' in k for k in s3.puts) and index['triangles'] == 249978      # not queued again


def test_a_heavy_model_that_cannot_lose_triangles_keeps_the_uploaded_one(monkeypatch, tmp_path):
    """Nothing gets it under the limit: no copy, and the index says it was looked at."""
    s3 = _HeavyS3(249978)
    out, calls, index = _prepare_heavy(monkeypatch, tmp_path, s3, share=0.9)
    assert not any('/RENDER0/' in k for k in s3.puts) and out['geometry'] == {} and index['triangles'] == 249978
    tried = [c for c in calls if 'heavy0' in Path(c[3]).stem and 'mjs' not in c[1]]
    assert [next(a for a in c if a.startswith('--error-mm')) for c in tried] == ['--error-mm=1', '--error-mm=2',
                                                                                 '--error-mm=3', '--error-mm=8',
                                                                                 '--error-mm=20', '--error-mm=50']
    assert sum(_script(c, 'glb_decimate.py') for c in calls) == 1                  # the render copy only


def test_a_heavy_model_with_a_broken_uv_is_forced_under_the_limit(monkeypatch, tmp_path):
    """prod 2026-12-28, a chair: one UV island per triangle, 2% removed. Reduced by shape, it is stored for the renderer
    and the editor although it keeps more than EDITOR_KEEP_SHARE."""
    s3 = _HeavyS3(249978)
    out, calls, index = _prepare_heavy(monkeypatch, tmp_path, s3, share=0.98, forced=192870, reducible=True,
                                       decimated=99000)
    copy = p.render_copy_key(HEAVY_URL, '"e"')
    assert copy in s3.puts and 'LOD0' in out['geometry'] and index['heavyStep'] == p.HEAVY_FORCE
    shaped = [c for c in calls if c[1].endswith('glb_force_lod0.mjs')]
    forced = [c for c in shaped if '--max=199999' in c or '--max=100999' in c]     # editor, renderer
    assert len(forced) == 2 and sum(_script(c, 'glb_decimate.py') for c in calls) == 1
    # lod_v2.js left 98% at LOD1 / LOD2 as well: reduced by shape to their own targets
    assert sorted(c[5] for c in shaped if c not in forced and '--by-material' in c) == ['--max=61194', '--max=89242']
    assert ['--errors-mm=2,3' in c for c in forced] == ['--by-material' in c for c in forced]
    assert ['--by-material' in c for c in forced].count(True) == 1           # the editor model came without textures
    levels = [c for c in calls if c[1].endswith('lod_v2.js')]                # LOD1 / LOD2 are made from the joined LOD0
    assert [Path(c[2]).name for c in levels] == ['lod0.glb', 'lod0.glb']


def test_a_failed_editor_lod0_keeps_lod1_and_lod2(monkeypatch, tmp_path):
    for code, stored in ((1, True), (-signal.SIGKILL, False)):     # killed for memory: no marker, tried again later
        s3 = _HeavyS3(249978)
        out, _, index = _prepare_heavy(monkeypatch, tmp_path, s3, fail=('lod0', code))
        assert set(out['geometry']) == set(index['geometry']) == {'LOD1', 'LOD2'}
        assert any('/LOD/editor/' in k for k in s3.puts) is stored


def test_a_failed_render_copy_is_final_unless_memory_or_s3_failed(monkeypatch, tmp_path):
    s3 = _HeavyS3(249978)
    out, _, index = _prepare_heavy(monkeypatch, tmp_path, s3, fail=('heavy0', 1))
    assert set(out['models']) == set(p.LEVELS) and index['triangles'] == 249978      # the tool cannot: not queued again
    assert not any('/RENDER0/' in k for k in s3.puts)
    try:
        _prepare_heavy(monkeypatch, tmp_path, _HeavyS3(249978), fail=('heavy0', -signal.SIGKILL))
        raise AssertionError('expected the memory kill')
    except subprocess.CalledProcessError as exc:
        assert p.out_of_memory(exc)                                                 # prepare_all runs it alone
    s3 = _HeavyS3(249978)
    monkeypatch.setattr(p, 'put_once', lambda s3, target, name, path, version: (_ for _ in ()).throw(
        p.ClientError({'Error': {'Code': 'SlowDown'}}, 'PutObject')) if '/RENDER0/' in name else None)
    _, _, index = _prepare_heavy(monkeypatch, tmp_path, s3)
    assert 'triangles' not in index


def test_render_copy_key_follows_the_registered_url_and_file():
    # the same values are checked in render-package-fast scripts/tests/test_blend_asset_source.py
    assert p.render_copy_key(HEAVY_URL, '"e"') == 'modelings/M1/LOD/RENDER0/249b63a10b7ec81266b4/4f14ac8caa8e82ecf9c0/M1.glb'
    assert (p.render_copy_key('https://resources.archisketch.com/product/P1/v1/Render/P1.gltf', '"e"')
            == 'modelings/P1/LOD/PRODUCT0/af1d9b0231364d501b22/4f14ac8caa8e82ecf9c0/P1.glb')
    assert p.render_copy_key(HEAVY_URL, '"e2"') != p.render_copy_key(HEAVY_URL, '"e"')
    for url in ('https://resources.archisketch.com/product/P1/v1/3d/P1.gltf',
                'https://resources.archisketch.com/modelings/M1/EDITOR/17/M1.gltf',
                'https://resources.archisketch.com/modelings/M1/RENDER/17/M1.json'):
        assert p.render_copy_key(url, '"e"') is None


def test_loose_triangles_are_never_reduced(monkeypatch, tmp_path):
    """glb_force_lod0.mjs exit 4: lod_v2.js would shrink every loose triangle and leave holes."""
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1].endswith('glb_force_lod0.mjs'):
            raise subprocess.CalledProcessError(4, cmd, stderr=b'loose triangles')
    monkeypatch.setattr(p.subprocess, 'run', run)
    try:
        p.reduce_heavy(tmp_path / 'a.glb', tmp_path / 'heavy0.glb', 249978, tmp_path, None, '--codec=none', True)
        raise AssertionError('expected a refusal')
    except subprocess.CalledProcessError as exc:
        assert exc.returncode == 4
    assert not any(c[1].endswith('lod_v2.js') for c in calls)


@pytest.mark.skipif(not os.environ.get('EB_LOD_TOOL') or not shutil.which('node'), reason='needs EB_LOD_TOOL and node')
def test_a_forced_model_carries_no_unused_data(tmp_path):
    """2026-12-28: the source's vertices stayed in the file, 43 MB instead of 17 MB."""
    n, pos, nor, uv = 60, [], [], []
    for x in range(n):
        for y in range(n):
            for tri in (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))):
                shift = len(pos) % 7   # every triangle is its own UV island of a repeating texture
                for dx, dy in tri:
                    pos += [(x + dx) / n, 0.0, -(y + dy) / n]
                    nor += [0.0, 1.0, 0.0]
                    uv += [dx + shift, dy + 2.0 * (x % 5)]
    count = len(pos) // 3
    blob = struct.pack(f'<{len(pos) + len(nor) + len(uv)}f', *pos, *nor, *uv) + struct.pack(f'<{count}I', *range(count))
    sizes = [count * 12, count * 12, count * 8, count * 4]
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
           'materials': [{'name': 'm'}], 'buffers': [{'byteLength': len(blob)}],
           'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'NORMAL': 1, 'TEXCOORD_0': 2}, 'indices': 3,
                                       'material': 0}]}],
           'bufferViews': [{'buffer': 0, 'byteOffset': sum(sizes[:i]), 'byteLength': s} for i, s in enumerate(sizes)],
           'accessors': [{'bufferView': i, 'componentType': 5125 if i == 3 else 5126, 'count': count, 'type': t}
                         for i, t in enumerate(('VEC3', 'VEC3', 'VEC2', 'SCALAR'))]}
    doc['accessors'][0].update(min=[0, 0, -1], max=[1, 0, 0])
    text = json.dumps(doc).encode()
    text += b' ' * (-len(text) % 4)
    source, out = tmp_path / 'in.glb', tmp_path / 'out.glb'
    source.write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(blob)) + struct.pack('<I4s', len(text), b'JSON')
                       + text + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
    subprocess.run(['node', str(Path(p.__file__).parent / 'glb_force_lod0.mjs'), str(source), str(out), '--target=1000',
                    '--max=5000'], check=True, capture_output=True, timeout=60)
    data = out.read_bytes()
    made = json.loads(data[20:20 + struct.unpack('<I', data[12:16])[0]])
    used = {a for m in made['meshes'] for q in m['primitives'] for a in (*q['attributes'].values(), q['indices'])}
    assert used == set(range(len(made['accessors'])))
    assert len(data) < source.stat().st_size / 2
    # LOD1 / LOD2 take only copies of a few materials: a model of different ones keeps what lod_v2.js made
    refused = subprocess.run(['node', str(Path(p.__file__).parent / 'glb_force_lod0.mjs'), str(source), str(out),
                              '--target=1000', '--max=5000', '--copies-only'], capture_output=True, text=True, timeout=60)
    assert refused.returncode == 3 and 'not copies of a few materials' in refused.stderr


@pytest.mark.skipif(not os.environ.get('EB_LOD_TOOL') or not shutil.which('node'), reason='needs EB_LOD_TOOL and node')
def test_a_heavy_input_stores_identical_images_once_and_keeps_the_materials(tmp_path):
    png = bytes.fromhex('89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c4944415408d763f8cfc0'
                        '000003010100c9fe92ef0000000049454e44ae426082')
    png += b'\0' * (-len(png) % 4)
    blob = struct.pack('<9f3I', 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 2) + png + png
    lengths = [36, 12, len(png), len(png)]
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
           'images': [{'bufferView': 2, 'mimeType': 'image/png'}, {'bufferView': 3, 'mimeType': 'image/png'}],
           'textures': [{'source': 0}, {'source': 1}],
           'materials': [{'name': n, 'pbrMetallicRoughness': {'baseColorTexture': {'index': i}}}
                         for i, n in enumerate(('seat', 'back'))],
           'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1, 'material': i} for i in (0, 1)]}],
           'buffers': [{'byteLength': len(blob)}],
           'bufferViews': [{'buffer': 0, 'byteOffset': sum(lengths[:i]), 'byteLength': n} for i, n in enumerate(lengths)],
           'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3', 'min': [0, 0, 0],
                          'max': [1, 1, 0]}, {'bufferView': 1, 'componentType': 5125, 'count': 3, 'type': 'SCALAR'}]}
    text = json.dumps(doc).encode()
    text += b' ' * (-len(text) % 4)
    source, out = tmp_path / 'in.glb', tmp_path / 'out.glb'
    source.write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(blob)) + struct.pack('<I4s', len(text), b'JSON')
                       + text + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
    p.heavy_input(source, out, Path(os.environ['EB_LOD_TOOL']), True)
    data = out.read_bytes()
    made = json.loads(data[20:20 + struct.unpack('<I', data[12:16])[0]])
    assert len(made['images']) == 1
    assert [m['name'] for m in made['materials']] == ['seat', 'back']


def test_stacked_copies_count_as_removed_and_set_the_target(monkeypatch, tmp_path):
    """300,000 triangles of which 100,000 are stacked copies: half of the 200,000 left, and the share is against 300,000."""
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1].endswith('glb_unstack.mjs'):
            Path(cmd[3]).write_bytes(b'single')
            return subprocess.CompletedProcess(cmd, 0, b'{"removed": 100000, "triangles": 300000}\n')
        if cmd[1].endswith('glb_force_lod0.mjs'):
            raise subprocess.CalledProcessError(3, cmd, stderr=b'the UV is an atlas')
        if cmd[1].endswith('lod_v2.js'):
            Path(cmd[3]).with_suffix('.json').write_text(
                json.dumps({'share': 0.95, 'before': 200000, 'after': 190000, 'limit': None}))
    monkeypatch.setattr(p.subprocess, 'run', run)
    info = p.reduce_heavy(tmp_path / 'a.glb', tmp_path / 'heavy0.glb', 300000, tmp_path, None, '--codec=none', True)
    assert '--ratio=0.5000' in next(c for c in calls if c[1].endswith('lod_v2.js'))
    assert info['before'] == 300000 and round(info['share'], 2) == 0.63 and p.worth_storing(info)


@pytest.mark.skipif(not os.environ.get('EB_LOD_TOOL') or not shutil.which('node'), reason='needs EB_LOD_TOOL and node')
def test_a_heavy_input_keeps_one_of_the_stacked_triangles(tmp_path):
    blob = struct.pack('<9f6I', 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 2, 0, 1, 2)
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
           'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1}]}],
           'buffers': [{'byteLength': len(blob)}],
           'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': 36}, {'buffer': 0, 'byteOffset': 36, 'byteLength': 24}],
           'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3', 'min': [0, 0, 0],
                          'max': [1, 1, 0]}, {'bufferView': 1, 'componentType': 5125, 'count': 6, 'type': 'SCALAR'}]}
    text = json.dumps(doc).encode()
    text += b' ' * (-len(text) % 4)
    source, out = tmp_path / 'in.glb', tmp_path / 'out.glb'
    source.write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(blob)) + struct.pack('<I4s', len(text), b'JSON')
                       + text + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
    assert p.heavy_input(source, out, Path(os.environ['EB_LOD_TOOL']), True) == 1
    data = out.read_bytes()
    made = json.loads(data[20:20 + struct.unpack('<I', data[12:16])[0]])
    assert made['accessors'][made['meshes'][0]['primitives'][0]['indices']]['count'] == 3


@pytest.mark.skipif(not os.environ.get('EB_LOD_TOOL') or not shutil.which('node'), reason='needs EB_LOD_TOOL and node')
def test_a_heavy_input_leaves_no_gap_in_the_uv_sets(tmp_path):
    """An uploaded model has three UV sets. Removing only the second leaves glTF that lod_v2.js refuses."""
    blob = struct.pack('<9f6f3I', 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 2)
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
           'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'TEXCOORD_0': 1, 'TEXCOORD_1': 1, 'TEXCOORD_2': 1},
                                       'indices': 2}]}],
           'buffers': [{'byteLength': len(blob)}],
           'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': 36}, {'buffer': 0, 'byteOffset': 36, 'byteLength': 24},
                           {'buffer': 0, 'byteOffset': 60, 'byteLength': 12}],
           'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3', 'min': [0, 0, 0],
                          'max': [1, 1, 0]}, {'bufferView': 1, 'componentType': 5126, 'count': 3, 'type': 'VEC2'},
                         {'bufferView': 2, 'componentType': 5125, 'count': 3, 'type': 'SCALAR'}]}
    text = json.dumps(doc).encode()
    text += b' ' * (-len(text) % 4)
    source, out = tmp_path / 'in.glb', tmp_path / 'out.glb'
    source.write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(blob)) + struct.pack('<I4s', len(text), b'JSON')
                       + text + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
    p.heavy_input(source, out, Path(os.environ['EB_LOD_TOOL']), True)
    data = out.read_bytes()
    made = json.loads(data[20:20 + struct.unpack('<I', data[12:16])[0]])
    assert sorted(made['meshes'][0]['primitives'][0]['attributes']) == ['POSITION', 'TEXCOORD_0']


@pytest.mark.skipif(not os.environ.get('EB_LOD_TOOL') or not shutil.which('node'), reason='needs EB_LOD_TOOL and node')
def test_editor_input_loses_only_the_third_uv_set_and_up(tmp_path):
    """Two UV sets: the file is not touched. Three or four: the first two stay."""
    def glb(sets):
        blob = struct.pack('<9f6f3I', 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 2)
        attributes = {'POSITION': 0, **{f'TEXCOORD_{i}': 1 for i in range(sets)}}
        doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
               'meshes': [{'primitives': [{'attributes': attributes, 'indices': 2}]}],
               'buffers': [{'byteLength': len(blob)}],
               'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': 36}, {'buffer': 0, 'byteOffset': 36, 'byteLength': 24},
                               {'buffer': 0, 'byteOffset': 60, 'byteLength': 12}],
               'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3', 'min': [0, 0, 0],
                              'max': [1, 1, 0]}, {'bufferView': 1, 'componentType': 5126, 'count': 3, 'type': 'VEC2'},
                             {'bufferView': 2, 'componentType': 5125, 'count': 3, 'type': 'SCALAR'}]}
        text = json.dumps(doc).encode()
        text += b' ' * (-len(text) % 4)
        path = tmp_path / f'{sets}.glb'
        path.write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(blob)) + struct.pack('<I4s', len(text), b'JSON')
                         + text + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
        return path

    def two_uvs(path):
        tool = os.environ['EB_LOD_TOOL']
        subprocess.run(['node', str(p.HERE / 'glb_two_uvs.mjs'), str(path), str(path)], check=True, capture_output=True,
                       env={**os.environ, 'EB_LOD_TOOL': tool})

    def attributes(path):
        data = path.read_bytes()
        made = json.loads(data[20:20 + struct.unpack('<I', data[12:16])[0]])
        return sorted(made['meshes'][0]['primitives'][0]['attributes'])

    for sets in (1, 2):
        path = glb(sets)
        before = path.read_bytes()
        two_uvs(path)
        assert path.read_bytes() == before
    for sets in (3, 4):
        path = glb(sets)
        two_uvs(path)
        assert attributes(path) == ['POSITION', 'TEXCOORD_0', 'TEXCOORD_1']


@pytest.mark.parametrize('code, expected', [(0, 0.35), (3, None), (4, None)])
def test_a_heavy_level_replaces_the_file_only_when_the_model_is_the_tools_kind(monkeypatch, tmp_path, code, expected):
    """A chair of 249,978 triangles kept 98% at LOD1 (2026-12-28): reduced by shape instead. Other models keep
    what lod_v2.js made."""
    made, calls = tmp_path / 'lod1.glb', []
    made.write_bytes(b'lod_v2')

    def run(cmd, **kwargs):
        if cmd[1].endswith('glb_force_lod0.mjs'):
            calls.append(cmd)
            if code:
                raise subprocess.CalledProcessError(code, cmd)
            Path(cmd[3]).write_bytes(b'shaped')
            Path(cmd[3]).with_suffix('.json').write_text(json.dumps({'after': 87500}))
    monkeypatch.setattr(p.subprocess, 'run', run)
    assert p.heavy_level(tmp_path / 'a.glb', made, 'LOD1', 250000, tmp_path, None, textured=False) == expected
    assert made.read_bytes() == (b'lod_v2' if code else b'shaped')
    assert '--target=87500' in calls[0] and '--by-material' in calls[0]


def test_only_a_model_reduced_by_shape_gets_new_level_names(monkeypatch, tmp_path):
    """Thousands of heavy models keep their result: they must not be made again (production names)."""
    def names(levels, reducible):
        monkeypatch.setattr(p, 'HEAVY_LEVELS', levels)
        out, _, index = _prepare_heavy(monkeypatch, tmp_path, _HeavyS3(249978), reducible=reducible)
        assert index['heavyStep'] == 'f1'
        return out['models'], out['geometry']
    mine, other = p.HEAVY_LEVELS, {'LOD1': (0.3, '2'), 'LOD2': (0.1, '6')}
    assert names(mine, False) == names(other, False)
    (models, geometry), (models2, geometry2) = names(mine, True), names(other, True)
    assert models['LOD0'] == models2['LOD0'] and geometry != geometry2
    assert models['LOD1'] != models2['LOD1'] and models['LOD2'] != models2['LOD2']


@pytest.mark.parametrize('change, expected', [({}, True), ({'vertices': 1}, False), ({'looks': 9}, False),
                                              ({'normal': True}, False), ({'prims': 1}, False)])
def test_the_names_change_only_for_copies_of_a_few_materials(monkeypatch, change, expected):
    prims, corners = change.get('prims', 36), 3 * p.HEAVY_TRIANGLES
    count = corners if 'vertices' not in change else corners // 3
    accessors = [{'count': count // prims}, {'count': corners // prims}]
    materials = [{'pbrMetallicRoughness': {'roughnessFactor': i % change.get('looks', 2)},
                  **({'normalTexture': {}} if change.get('normal') else {})} for i in range(prims)]
    doc = {'accessors': accessors, 'materials': materials,
           'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1}] * prims}]}
    monkeypatch.setattr(p, 'source_json', lambda *a: doc)
    monkeypatch.setattr(p, 'triangle_count', lambda d: p.HEAVY_TRIANGLES)
    assert p.shape_reducible(None, 'b', 'k', {}) is expected


@pytest.mark.skipif(not os.environ.get('EB_LOD_TOOL') or not shutil.which('node'), reason='needs EB_LOD_TOOL and node')
def test_a_textured_material_without_uv_gets_one(tmp_path):
    png = bytes.fromhex('89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de0000000c4944415408d763f8cfc0'
                        '000003010100c9fe92ef0000000049454e44ae426082')
    png += b'\0' * (-len(png) % 4)
    blob = struct.pack('<9f3I', 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 2) + png
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
           'images': [{'bufferView': 2, 'mimeType': 'image/png'}], 'textures': [{'source': 0}],
           'materials': [{'name': 'seat', 'normalTexture': {'index': 0}}],
           'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1, 'material': 0}]}],
           'buffers': [{'byteLength': len(blob)}],
           'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': 36}, {'buffer': 0, 'byteOffset': 36, 'byteLength': 12},
                           {'buffer': 0, 'byteOffset': 48, 'byteLength': len(png)}],
           'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3', 'min': [0, 0, 0],
                          'max': [1, 1, 0]}, {'bufferView': 1, 'componentType': 5125, 'count': 3, 'type': 'SCALAR'}]}
    text = json.dumps(doc).encode()
    text += b' ' * (-len(text) % 4)
    source, out = tmp_path / 'in.glb', tmp_path / 'out.glb'
    source.write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(blob)) + struct.pack('<I4s', len(text), b'JSON')
                       + text + struct.pack('<I4s', len(blob), b'BIN\0') + blob)
    p.heavy_input(source, out, Path(os.environ['EB_LOD_TOOL']), True)
    data = out.read_bytes()
    made = json.loads(data[20:20 + struct.unpack('<I', data[12:16])[0]])
    assert 'TEXCOORD_0' in made['meshes'][0]['primitives'][0]['attributes']
