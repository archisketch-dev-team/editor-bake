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
            shutil.copy(ROOT / bucket / key, path)
        def upload_file(self, path, bucket, key):
            (ROOT / bucket / key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, ROOT / bucket / key)
    def client(name):
        return Client()
''')


def run(tmp_path, folder, write, lines):
    (tmp_path / 'fake').mkdir(exist_ok=True)
    (tmp_path / 'fake' / 'boto3.py').write_text(FAKE_BOTO3)
    env = {'PYTHONPATH': str(tmp_path / 'fake'), 'FAKE_S3': str(tmp_path / 's3'), 'PATH': '/usr/bin:/bin'}
    out = subprocess.run([sys.executable, str(HELPER), 'bucket', 'projects/_bake-assets/model-cache',
                          str(folder), write], input=''.join(line + '\n' for line in lines),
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
