"""Shared model cache helper against a fake boto3 (a folder stands in for the bucket)."""
import subprocess
import sys
import textwrap
from pathlib import Path

HELPER = Path(__file__).resolve().parents[1] / 'pipeline' / 'model_cache_s3.py'
KEY = 'a' * 40

FAKE_BOTO3 = textwrap.dedent('''
    import os, shutil
    from pathlib import Path
    from botocore.exceptions import ClientError
    ROOT = Path(os.environ['FAKE_S3'])
    class Client:
        def head_object(self, Bucket, Key):
            if not (ROOT / Bucket / Key).exists():
                raise ClientError({'Error': {'Code': '404'}}, 'HeadObject')
        def download_file(self, bucket, key, path):
            if not (ROOT / bucket / key).exists():   # boto3 heads the object first: a missing key is a 404
                raise ClientError({'Error': {'Code': '404'}}, 'HeadObject')
            shutil.copy(ROOT / bucket / key, path)
        def upload_file(self, path, bucket, key):
            (ROOT / bucket / key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, ROOT / bucket / key)
    def client(name):
        return Client()
''')


def run(tmp_path, folder, write, lines, prefix='projects/_bake-assets/model-cache', extra=()):
    (tmp_path / 'fake').mkdir(exist_ok=True)
    (tmp_path / 'fake' / 'boto3.py').write_text(FAKE_BOTO3)
    env = {'PYTHONPATH': str(tmp_path / 'fake'), 'FAKE_S3': str(tmp_path / 's3'), 'PATH': '/usr/bin:/bin'}
    out = subprocess.run([sys.executable, str(HELPER), 'bucket', prefix,
                          str(folder), write, *extra], input=''.join(line + '\n' for line in lines),
                         capture_output=True, text=True, env=env, check=True)
    return [line.split(' ')[0] for line in out.stdout.splitlines()]


def test_put_then_get_on_an_empty_worker(tmp_path):
    first = tmp_path / 'worker1'
    first.mkdir()
    (first / f'{KEY}.blend').write_bytes(b'blend')
    (first / f'{KEY}.json').write_text('{"faces": 1}')
    assert run(tmp_path, first, '1', [f'put {KEY}']) == ['ok']

    second = tmp_path / 'worker2'   # a new Job: nothing on disk
    assert run(tmp_path, second, '0', [f'get {KEY}', f'get {"b" * 40}']) == ['hit', 'miss']
    assert (second / f'{KEY}.blend').read_bytes() == b'blend'
    assert (second / f'{KEY}.json').read_text() == '{"faces": 1}'


def test_read_only_run_and_bad_key_never_write(tmp_path):
    folder = tmp_path / 'worker'
    folder.mkdir()
    (folder / f'{KEY}.blend').write_bytes(b'blend')
    (folder / f'{KEY}.json').write_text('{}')
    answers = run(tmp_path, folder, '0', [f'put {KEY}', 'get ../x'])
    assert answers == ['err', 'err']
    assert not (tmp_path / 's3').exists()


LOD0 = 'projects/_bake-assets/model-cache/lod0'


def test_lod0_records_without_a_blend_and_budget_keys(tmp_path):
    """build_reduced_blend.py: a kept mesh stores only its json, a budget reduction uses 'budget-<key>'."""
    first = tmp_path / 'worker1'
    first.mkdir()
    kept, budget = 'c' * 40, 'budget-' + 'd' * 40
    (first / f'{kept}.json').write_text('{"changed": false}')
    (first / f'{budget}.blend').write_bytes(b'reduced')
    (first / f'{budget}.json').write_text('{"changed": true}')
    assert run(tmp_path, first, '1', [f'put {kept}', f'put {budget}'], LOD0, ['--optional-blend']) == ['ok', 'ok']
    assert not (tmp_path / 's3' / 'bucket' / LOD0 / f'{kept}.blend').exists()

    second = tmp_path / 'worker2'
    answers = run(tmp_path, second, '0', [f'get {kept}', f'get {budget}', f'get budget-{"e" * 40}'], LOD0,
                  ['--optional-blend'])
    assert answers == ['hit', 'hit', 'miss']
    assert (second / f'{kept}.json').read_text() == '{"changed": false}'
    assert not (second / f'{kept}.blend').exists()
    assert (second / f'{budget}.blend').read_bytes() == b'reduced'


def test_model_cache_still_needs_both_files(tmp_path):
    """Without --optional-blend a json-only entry is an error, not a hit (furn_lm needs the blend)."""
    first = tmp_path / 'worker1'
    first.mkdir()
    (first / f'{KEY}.json').write_text('{}')
    assert run(tmp_path, first, '1', [f'put {KEY}']) == ['err']
    (tmp_path / 's3' / 'bucket' / 'projects/_bake-assets/model-cache').mkdir(parents=True, exist_ok=True)
    (tmp_path / 's3' / 'bucket' / 'projects/_bake-assets/model-cache' / f'{KEY}.json').write_text('{}')
    second = tmp_path / 'worker2'
    assert run(tmp_path, second, '0', [f'get {KEY}']) == ['err']
    assert not (second / f'{KEY}.json').exists()
