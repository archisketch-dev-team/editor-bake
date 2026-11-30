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
