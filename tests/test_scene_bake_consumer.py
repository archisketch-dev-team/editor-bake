"""Scene bake consumer without S3 or RabbitMQ: a fake bucket with ETag conditions and an injected clock."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import scene_bake_consumer as c  # noqa: E402

JOB = {'projectId': 'p1', 'floorplanId': 'f1', 'bakeId': 'b1', 'renderUuid': 'u' * 8}
KEY = 'projects/p1/bake/b1/status.json'


def test_parse_snapshot_without_render_shot():
    snapshot = {**JOB, 'env': c.ENV, 'snapshotId': 'snapshot-1', 'enterpriseId': 'enterprise-1'}
    snapshot.pop('renderUuid')
    assert c.parse_job(json.dumps(snapshot)) == {k: v for k, v in snapshot.items() if k != 'env'}
    assert c.parse_job(json.dumps({**JOB, 'env': c.ENV})) == JOB
    with pytest.raises(ValueError, match='ambiguous'):
        c.parse_job(json.dumps({**snapshot, 'renderUuid': JOB['renderUuid']}))


class FakeS3:
    def __init__(self):
        self.objects, self.version, self.puts, self.before_put = {}, 0, [], None

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise ClientError({'Error': {'Code': 'NoSuchKey'}}, 'GetObject')
        body, etag = self.objects[Key]
        return {'Body': _Body(body), 'ETag': etag}

    def put_object(self, Bucket, Key, Body, IfMatch=None, IfNoneMatch=None, **kwargs):
        if '/logs/' in Key:
            self.logs = {**getattr(self, 'logs', {}), Key: Body}
            return {'ETag': '"log"'}
        if self.before_put:
            hook, self.before_put = self.before_put, None
            hook()
        current = self.objects.get(Key)
        if (IfMatch and (current is None or current[1] != IfMatch)) or (IfNoneMatch and current is not None):
            raise ClientError({'Error': {'Code': 'PreconditionFailed'}}, 'PutObject')
        self.version += 1
        self.objects[Key] = (Body, f'"{self.version}"')
        self.puts.append(json.loads(Body))
        return {'ETag': f'"{self.version}"'}

    def server_write(self, **status):   # what dashboard-was does (no condition)
        self.version += 1
        self.objects[KEY] = (json.dumps(status).encode(), f'"{self.version}"')

    def status(self):
        return json.loads(self.objects[KEY][0])


class _Body:
    def __init__(self, data):
        self.data = data

    def read(self, *a):
        return self.data

    def close(self):
        pass


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def run_with_polls(clock, seconds, store=None, after=None):
    """A fake bake that lasts `seconds` and calls poll() every 30 s, like run_bake."""
    def run(job, poll):
        for _ in range(seconds // 30):
            clock.now += 30
            if poll():
                return c.CANCELED, ''
        if after:
            after()
        return 0, ''
    return run


def test_no_update_before_ten_minutes_then_every_30_seconds():
    s3, clock = FakeS3(), Clock()
    done = lambda: s3.server_write(state='optimized_ready', viewer='v')
    c.handle_job(s3, JOB, run_with_polls(clock, 570, after=done), clock=clock)
    assert [p['state'] for p in s3.puts[:1]] == ['baking']
    # claim + the final merge; no heartbeat in between
    assert len([p for p in s3.puts if p['state'] == 'baking']) == 1

    s3, clock = FakeS3(), Clock()
    c.handle_job(s3, JOB, run_with_polls(clock, 690, after=done), clock=clock)
    # polls at 600, 630, 660, 690 seconds write a heartbeat; before 600 none did (570 s test above)
    assert len([p for p in s3.puts if p['state'] == 'baking']) == 1 + 4
    assert all('updatedAt' in p and p['claimUntil'] > clock.now for p in s3.puts if p['state'] == 'baking')


def test_progress_publishes_before_heartbeat_and_deduplicates_udim_pages(tmp_path, monkeypatch):
    from bake_progress import report

    s3, clock = FakeS3(), Clock()
    path = tmp_path / 'runs' / JOB['bakeId'] / 'progress.jsonl'
    path.parent.mkdir(parents=True)
    monkeypatch.setenv('BAKE_PROGRESS_FILE', str(path))

    def run(job, poll):
        report('lod', state='done', completed=3, total=3)
        report('space', total=4, tiles=[1001, 1002])
        report('space', tiles=[1002, 1003])
        clock.now += 30
        assert poll() is False
        assert s3.status()['progress'] == {
            'lod': {'state': 'done', 'completed': 3, 'total': 3},
            'space': {'state': 'running', 'completed': 3, 'total': 4},
        }
        count = len(s3.puts)
        assert poll() is False
        assert len(s3.puts) == count
        report('space', state='done', tiles=[1004])
        report('furniture', state='running')
        clock.now += 30
        assert poll() is False
        assert s3.status()['progress']['space'] == {'state': 'done', 'completed': 4, 'total': 4}
        assert s3.status()['progress']['furniture'] == {'state': 'running'}
        return 1, 'bake failed'

    c.handle_job(s3, JOB, run, clock=clock, root=tmp_path)
    assert s3.status()['state'] == 'failed'
    assert s3.status()['progress']['space']['completed'] == 4


def test_cancel_stops_run_and_keeps_status():
    s3, clock = FakeS3(), Clock()
    calls = []

    def run(job, poll):
        for i in range(10):
            clock.now += 30
            if i == 2:
                s3.server_write(state='canceled', reason='canceled_by_user')
            calls.append(i)
            if poll():
                return c.CANCELED, ''
        return 0, ''
    c.handle_job(s3, JOB, run, clock=clock)
    assert calls == [0, 1, 2]
    assert s3.status() == {'state': 'canceled', 'reason': 'canceled_by_user'}


def test_cancel_during_heartbeat_etag_conflict_is_kept():
    s3, clock = FakeS3(), Clock()

    def run(job, poll):
        clock.now += 600
        s3.before_put = lambda: s3.server_write(state='canceled', reason='canceled_by_user')
        assert poll() is True      # read said baking, the write lost the race, the re-read says canceled
        return c.CANCELED, ''
    c.handle_job(s3, JOB, run, clock=clock)
    assert s3.status()['state'] == 'canceled'


def test_redelivered_job_takes_over_a_dead_claim(monkeypatch):
    # 2026-11-30 prod: a ScaledJob update killed the running Job; the redelivered message waited for the
    # dead worker's claim (up to CLAIM_SECONDS) and the editor showed a delay for 40 minutes.
    s3, clock = FakeS3(), Clock()
    s3.server_write(state='baking', claimUntil=clock.now + c.CLAIM_SECONDS)
    monkeypatch.setattr(c.time, 'sleep', lambda s: pytest.fail('must not wait for a dead claim'))
    ran = []
    c.handle_job(s3, JOB, lambda job, poll: (ran.append(1), s3.server_write(state='optimized_ready', viewer='v'),
                                             (0, ''))[2], clock=clock, redelivered=True)
    assert ran == [1]


def test_first_delivery_still_waits_for_a_live_claim(monkeypatch):
    s3, clock = FakeS3(), Clock()
    s3.server_write(state='baking', claimUntil=clock.now + 30)
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        clock.now += seconds
    monkeypatch.setattr(c.time, 'sleep', sleep)
    c.handle_job(s3, JOB, lambda job, poll: (s3.server_write(state='optimized_ready', viewer='v'), (0, ''))[1],
                 clock=clock)
    assert waits and sum(waits) >= 30


def test_failed_bake_uploads_redacted_log_tails(tmp_path):
    runs = tmp_path / 'runs'
    (runs / JOB['bakeId'] / 'logs').mkdir(parents=True)
    (runs / f"{JOB['bakeId']}.run.out").write_bytes(b'x' * (c.LOG_TAIL_BYTES + 10) + b'\nTraceback: boom\n')
    (runs / JOB['bakeId'] / 'logs' / 'bake_furniture.log').write_text(
        'ok\n[DEBUG] AWS_SECRET_ACCESS_KEY: ****abcd\namqp://u:p@h/v\nCUDA error: out of memory\n')
    s3 = FakeS3()
    c.handle_job(s3, JOB, lambda job, poll: (1, 'pipeline failed, see run.out'), root=tmp_path)
    status = s3.status()
    assert status['state'] == 'failed' and sorted(status['logs']) == ['bake_furniture.log', 'run.out']
    prefix = f"projects/{JOB['projectId']}/bake/{JOB['bakeId']}/logs"
    run_out = s3.logs[f'{prefix}/run.out']
    assert len(run_out) <= c.LOG_TAIL_BYTES and run_out.endswith(b'Traceback: boom\n')
    furniture = s3.logs[f'{prefix}/bake_furniture.log'].decode()
    assert 'out of memory' in furniture and 'abcd' not in furniture and 'u:p@' not in furniture


def test_canceled_before_start_runs_nothing():
    s3 = FakeS3()
    s3.server_write(state='canceled', reason='canceled_by_user')
    c.handle_job(s3, JOB, lambda *a: pytest.fail('must not run'))
    assert s3.status()['state'] == 'canceled'


def test_cancel_while_run_fails_is_not_overwritten():
    s3 = FakeS3()
    c.handle_job(s3, JOB, lambda job, poll: (s3.server_write(state='canceled'), (1, 'x'))[1])
    assert s3.status() == {'state': 'canceled'}


def test_warnings_reach_the_final_state(tmp_path):
    s3, clock = FakeS3(), Clock()
    folder = tmp_path / 'runs' / 'b1'
    folder.mkdir(parents=True)
    (folder / 'skipped_models.json').write_text(json.dumps(
        [{'name': 'Chair A', 'reason': 'uv_failed'}, {'name': 'Chair A', 'reason': 'uv_failed'}, {'bad': 1}]))

    def run(job, poll):
        s3.server_write(state='optimized_ready', viewer='https://x/index.html', bakeId='b1')   # publish_s3 wrote it
        return 0, ''
    c.handle_job(s3, JOB, run, clock=clock, root=tmp_path)
    status = s3.status()
    assert status['state'] == 'optimized_ready' and status['viewer'] == 'https://x/index.html'
    assert status['warnings'] == [{'code': 'model_skipped', 'name': 'Chair A', 'reason': 'uv_failed'}]
    assert 'updatedAt' in status


def test_no_skipped_file_means_no_warnings(tmp_path):
    s3 = FakeS3()
    c.handle_job(s3, JOB, lambda job, poll: (s3.server_write(state='optimized_ready'), (0, ''))[1], root=tmp_path)
    assert 'warnings' not in s3.status()


@pytest.mark.parametrize('result, reason', [
    ((65, ''), 'source_floorplan_mismatch'), ((66, ''), 'enterprise_not_allowed'), ((124, ''), 'bake_timeout'),
    ((126, ''), 'worker_start_failed'), ((1, ''), 'bake_failed'), (3, 'bake_failed')])
def test_failure_reasons(result, reason):
    s3 = FakeS3()
    c.handle_job(s3, JOB, lambda job, poll: result)
    assert s3.status()['state'] == 'failed' and s3.status()['reason'] == reason


def test_exceptions_and_detail():
    s3 = FakeS3()
    c.handle_job(s3, JOB, lambda job, poll: (_ for _ in ()).throw(subprocess.TimeoutExpired('x', 1)))
    assert s3.status()['reason'] == 'bake_timeout'
    s3 = FakeS3()
    c.handle_job(s3, JOB, lambda job, poll: (_ for _ in ()).throw(OSError('no exec')))
    assert s3.status()['reason'] == 'worker_start_failed'
    s3 = FakeS3()
    c.handle_job(s3, JOB, lambda job, poll: (1, 'pipeline failed, see /home/u/runs/b1.run.out token=abc123 https://h/a?sig=1'))
    status = s3.status()
    assert status['reason'] == 'bake_failed'
    assert 'abc123' not in status['detail'] and 'https' not in status['detail'] and '/home/u' not in status['detail']
    assert 'pipeline failed' in status['detail']


def test_run_bake_kills_the_process_group_on_cancel(tmp_path, monkeypatch):
    pidfile = tmp_path / 'child.pid'
    script = tmp_path / 'bake.sh'
    script.write_text(f'#!/bin/bash\nsleep 120 &\necho $! > {pidfile}\necho "bake started" >&2\nwait\n')
    script.chmod(0o755)
    monkeypatch.setattr(c, 'RUNNER', script)
    monkeypatch.setattr(c, 'POLL_SECONDS', 0.3)
    polls = []
    real_clock = time.monotonic
    started = real_clock()
    # Simulate the old 110-minute limit passing before the first cancel check.
    old_deadline_clock = iter((0.0, 6601.0))
    monkeypatch.setattr(c.time, 'monotonic', lambda: next(old_deadline_clock, 6601.0))
    code, _ = c.run_bake(JOB, lambda: polls.append(1) or len(polls) >= 3)
    assert code == c.CANCELED and len(polls) == 3 and real_clock() - started < 20
    pid = int(pidfile.read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_run_bake_returns_exit_code_and_last_stderr_line(tmp_path, monkeypatch):
    script = tmp_path / 'bake.sh'
    script.write_text('#!/bin/bash\necho first >&2\necho "scene not created" >&2\nexit 1\n')
    script.chmod(0o755)
    monkeypatch.setattr(c, 'RUNNER', script)
    assert c.run_bake(JOB) == (1, 'scene not created')


def test_clean_root_keeps_only_the_lock(tmp_path):
    root = tmp_path / 'scene-bake'
    (root / 'runs' / 'b1' / 'web').mkdir(parents=True)
    (root / 'runs' / 'b1.run.out').write_text('log')
    (root / 'scenes').mkdir()
    (root / 'scenes' / 'b1-u.blend').write_bytes(b'x')
    (root / 'cache' / 'models').mkdir(parents=True)
    (root / c.LOCK_NAME).write_text('')
    outside = tmp_path / 'keep.txt'
    outside.write_text('stay')
    (root / 'link').symlink_to(outside)
    c.clean_root(root)
    assert [p.name for p in root.iterdir()] == [c.LOCK_NAME]
    assert outside.read_text() == 'stay'


def test_clean_root_refuses_a_shallow_path():
    with pytest.raises(ValueError):
        c.clean_root('/')
