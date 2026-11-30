"""Consume one scene-bake delivery on a GPU reserved for baking.

BAKE_ENV picks the environment (dev by default, or prod). The vhost, the status bucket and the env field that
dashboard-was writes into each request all follow it; BAKE_VHOST and BAKE_BUCKET override the defaults.
"""

import argparse
import fcntl
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
from bake_progress import read_progress


QUEUE = 'scene-bake'
ENVIRONMENTS = {'dev': ('/dev-render', 'dev-archisketch-resources'),
                'prod': ('/prod-render', 'archisketch-resources')}
ENV = os.environ.get('BAKE_ENV') or 'dev'
if ENV not in ENVIRONMENTS:
    raise SystemExit(f'BAKE_ENV must be one of {", ".join(ENVIRONMENTS)}')
VHOST = os.environ.get('BAKE_VHOST') or ENVIRONMENTS[ENV][0]
BUCKET = os.environ.get('BAKE_BUCKET') or ENVIRONMENTS[ENV][1]
RUNNER = Path(__file__).with_name('bake_project.sh').resolve()
JOB_FIELDS = ('projectId', 'floorplanId', 'bakeId')
MAX_JOB_SECONDS = 6600
CLAIM_SECONDS = 7000
MAX_DELIVERIES = 3   # quorum queue x-delivery-count: give up after the third failed delivery
PERMANENT_S3 = {'AccessDenied', 'AllAccessDisabled', 'InvalidAccessKeyId', 'SignatureDoesNotMatch', '403'}
log = logging.getLogger(__name__)


def parse_job(body):
    job = json.loads(body)
    if not isinstance(job, dict) or job.get('env') != ENV:
        raise ValueError(f'only {ENV} bake requests are accepted')
    for field in JOB_FIELDS:
        value = job.get(field)
        if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value):
            raise ValueError(f'invalid {field}')
    fields = ('snapshotId', 'enterpriseId') if job.get('snapshotId') is not None else ('renderUuid',)
    for field in fields:
        value = job.get(field)
        if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9-]{8,64}', value):
            raise ValueError(f'invalid {field}')
    if job.get('snapshotId') is not None and job.get('renderUuid') is not None:
        raise ValueError('ambiguous scene bake source')
    return {field: job[field] for field in (*JOB_FIELDS, *fields)}


def read_status(s3, key):
    try:
        response = s3.get_object(Bucket=BUCKET, Key=key)
    except ClientError as error:
        if error.response['Error']['Code'] in {'NoSuchKey', 'NotFound', '404'}:
            return {}, None
        raise
    body = response['Body']
    try:
        return json.load(body), response['ETag']
    finally:
        body.close()


def set_status(s3, key, job, state, previous_etag=None, **extra):
    status = dict(job, schema=1, state=state, updatedAt=datetime.now(timezone.utc).isoformat(), **extra)
    condition = {'IfMatch': previous_etag} if previous_etag else {'IfNoneMatch': '*'}
    return s3.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(status).encode(), ContentType='application/json',
                         CacheControl='no-cache', **condition)['ETag']


POLL_SECONDS = 30           # how often the running bake is checked for a cancel (read only)
HEARTBEAT_AFTER = 600       # a bake shorter than this writes nothing but its first 'baking' state
PRECONDITION = {'PreconditionFailed', 'ConditionalRequestConflict', '409', '412'}
TERMINAL = {'optimized_ready', 'failed', 'canceled'}
EXIT_REASONS = {65: 'source_floorplan_mismatch', 66: 'enterprise_not_allowed', 124: 'bake_timeout', 126: 'worker_start_failed'}
CANCELED = -15              # run_bake result when the status file turned to 'canceled'


def clean_detail(text, limit=200):
    """One short line without URLs, keys, long tokens or folder paths."""
    text = re.sub(r'[A-Za-z][A-Za-z0-9+.-]*://\S+', '<url>', str(text))
    text = re.sub(r'(?i)(token|secret|password|passwd|credential|authorization|api[_-]?key|access[_-]?key)(\S*\s*[=:]\s*)\S+',
                  r'\1\2<hidden>', text)
    text = re.sub(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b', '<hidden>', text)
    text = re.sub(r'\b[A-Za-z0-9+/_=-]{32,}\b', '<hidden>', text)
    text = re.sub(r'(?:/[\w.@=+-]+){2,}', lambda m: '/' + m.group().rsplit('/', 1)[-1], text)
    return ' '.join(text.split())[:limit]


def stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)   # also children that outlive the leader
    except ProcessLookupError:
        pass


def run_bake(job, poll=None):
    """Run bake_project.sh. Returns (exit code, last stderr line). poll() is called every POLL_SECONDS;
    a true answer (the bake was canceled) ends the whole process group and returns CANCELED."""
    env = dict(os.environ, BAKE_JOB_ID=job['bakeId'], BAKE_EXPECTED_FLOORPLAN=job['floorplanId'])
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', os.defpath)
    # Do not pass broker credentials to Blender or the asset tools.
    env.pop('BAKE_AMQP_URL', None)
    env.pop('BAKE_SOURCE_ENTERPRISE', None)
    if 'snapshotId' in job:
        env['BAKE_SOURCE_ENTERPRISE'] = job['enterpriseId']
    args = [str(RUNNER), ENV, job['projectId'], job.get('snapshotId') or job['renderUuid'], job['bakeId']]
    last = ['']

    def pump(stream):
        for line in stream:
            sys.stderr.write(line)
            if line.strip():
                last[0] = line.strip()
    deadline = time.monotonic() + MAX_JOB_SECONDS
    with subprocess.Popen(args, env=env, start_new_session=True, stderr=subprocess.PIPE, text=True,
                          errors='replace') as process:
        reader = threading.Thread(target=pump, args=(process.stderr,), daemon=True)
        reader.start()
        try:
            while True:
                try:
                    code = process.wait(timeout=POLL_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        stop_group(process)
                        return 124, 'bake exceeded the time limit'
                    if poll is not None and poll():
                        stop_group(process)
                        return CANCELED, ''
        finally:
            if process.poll() is None:
                stop_group(process)
            reader.join(timeout=5)
    return code, last[0]


def skipped_warnings(path):
    """warnings of the status file from skipped_models.json ([{name, reason}] written by the pipeline)."""
    try:
        items = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return []
    warnings, seen = [], set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get('name'), str):
            continue
        entry = (item['name'][:120], clean_detail(item.get('reason') or 'unknown', 60))
        if entry not in seen:
            seen.add(entry)
            warnings.append({'code': 'model_skipped', 'name': entry[0], 'reason': entry[1]})
    return warnings


def write_unless_canceled(s3, key, job, state, merge=False, **extra):
    """Write the final state, ETag conditional. A status the server turned to 'canceled' is never overwritten.
    Returns False when it was canceled. merge=True keeps the other fields of the status read (the publish step's)."""
    for _ in range(3):
        status, etag = read_status(s3, key)
        if status.get('state') == 'canceled':
            return False
        fields = dict(extra)
        if merge:
            fields = {**{k: v for k, v in status.items() if k not in {'state', 'schema', 'updatedAt', 'claimUntil'}}, **extra}
        try:
            set_status(s3, key, job, state, previous_etag=etag, **fields)
            return True
        except ClientError as error:
            if error.response['Error']['Code'] not in PRECONDITION:
                raise
    raise RuntimeError(f'status of {job["bakeId"]} keeps changing')


def handle_job(s3, job, run=run_bake, clock=time.time, root=None, redelivered=False):
    key = f"projects/{job['projectId']}/bake/{job['bakeId']}/status.json"
    while True:
        current, etag = read_status(s3, key)
        if current.get('state') in TERMINAL:
            return  # handled (or canceled before it started); a new attempt uses a new bakeId
        # The claim keeps a second delivery of the same bake (a duplicate message) from running it twice.
        # A redelivered message is different: the broker gives it out again only after the earlier consumer
        # dropped it (its Job was killed, e.g. by a ScaledJob update, or it nacked). That claim is dead, so
        # waiting for it would leave the bake idle for up to CLAIM_SECONDS while the editor shows a delay.
        if not redelivered and current.get('claimUntil', 0) > clock():
            time.sleep(10)
            continue
        try:
            set_status(s3, key, job, 'baking', previous_etag=etag, claimUntil=clock() + CLAIM_SECONDS)
            break
        except ClientError as error:
            if error.response['Error']['Code'] not in PRECONDITION:
                raise
    started = clock()
    canceled = []
    folder = Path(root if root is not None else os.environ.get('BAKE_ROOT', '.')) / 'runs' / job['bakeId']
    progress_path = folder / 'progress.jsonl'
    try:
        progress_path.unlink(missing_ok=True)
    except OSError:
        log.warning('Could not reset bake progress for %s', job['bakeId'])

    def poll():
        """Refresh new progress or the heartbeat, conditional on the ETag to preserve cancel."""
        try:
            status, current_etag = read_status(s3, key)
            if status.get('state') == 'canceled':
                canceled.append(True)
            elif status.get('state') == 'baking':
                progress = read_progress(progress_path)
                if progress == (status.get('progress') or {}) and clock() - started < HEARTBEAT_AFTER:
                    return False
                fields = {'progress': progress} if progress else {}
                try:
                    set_status(s3, key, job, 'baking', previous_etag=current_etag, claimUntil=clock() + CLAIM_SECONDS,
                               **fields)
                except ClientError as error:
                    if error.response['Error']['Code'] not in PRECONDITION:
                        raise
                    if read_status(s3, key)[0].get('state') == 'canceled':
                        canceled.append(True)
        except Exception:
            log.exception('Status check of bake %s failed; the bake goes on', job['bakeId'])
        return bool(canceled)

    detail = ''
    try:
        result = run(job, poll)
        exit_code, detail = result if isinstance(result, tuple) else (result, '')
    except subprocess.TimeoutExpired:
        exit_code, detail = 124, 'bake exceeded the time limit'
    except OSError as error:
        log.exception('Cannot start scene bake %s', job['bakeId'])
        exit_code, detail = 126, clean_detail(error)
    if canceled or exit_code == CANCELED:
        log.info('Bake %s was canceled; the status is left as the server wrote it', job['bakeId'])
        return
    status, _ = read_status(s3, key)
    if status.get('state') == 'canceled':
        return
    if status.get('state') == 'optimized_ready':
        extra = {}
        warnings = skipped_warnings(folder / 'skipped_models.json')
        if warnings:
            extra['warnings'] = warnings
        try:
            write_unless_canceled(s3, key, job, 'optimized_ready', merge=True, **extra)
        except Exception:
            log.exception('Cannot add warnings to the finished bake %s', job['bakeId'])
        return
    reason = EXIT_REASONS.get(exit_code, 'bake_failed')
    extra = {'detail': clean_detail(detail)} if detail else {}
    progress = read_progress(progress_path)
    if progress:
        extra['progress'] = progress
    logs = upload_failure_logs(s3, job, root)
    if logs:
        extra['logs'] = logs
    if write_unless_canceled(s3, key, job, 'failed', reason=reason, **extra):
        log.error('Bake %s failed (exit %s)', job['bakeId'], exit_code)


LOG_TAIL_BYTES = 256 * 1024
# The project folder is served by the resources CDN: lines that may name a credential are not uploaded.
_SECRET_LINE = re.compile(rb'(?i)(aws_|secret|passw|token|authoriz|api[_-]?key|x-api|amqp://|://[^/\s:@]+:[^@\s]+@)')


def redact_log(data):
    return b'\n'.join(b'[redacted]' if _SECRET_LINE.search(line) else line for line in data.split(b'\n'))


def upload_failure_logs(s3, job, root=None):
    """Copy the end of the run's logs to projects/<p>/bake/<bakeId>/logs/ before the work folder is emptied.

    2026-11-30 prod: a bake failed with 'pipeline failed, see ...run.out'; the pod log had the reason, but the
    GPU node was gone five minutes later and promtail does not run there, so nothing was left to read."""
    runs = Path(root if root is not None else os.environ.get('BAKE_ROOT', '.')) / 'runs'
    bake = job['bakeId']
    files = [runs / f'{bake}.scene.log', runs / f'{bake}.run.out', runs / f'{bake}.time']
    files += sorted((runs / bake / 'logs').glob('*')) if (runs / bake / 'logs').is_dir() else []
    prefix = f"projects/{job['projectId']}/bake/{bake}/logs"
    uploaded = []
    for path in files:
        if not path.is_file() or len(uploaded) >= 40:
            continue
        try:
            with path.open('rb') as source:
                size = source.seek(0, os.SEEK_END)
                source.seek(max(0, size - LOG_TAIL_BYTES))
                body = redact_log(source.read())
            name = path.name if path.parent == runs / bake / 'logs' else path.name.replace(f'{bake}.', '')
            s3.put_object(Bucket=BUCKET, Key=f'{prefix}/{name}', Body=body, ContentType='text/plain; charset=utf-8')
            uploaded.append(name)
        except Exception:
            log.exception('Cannot upload log %s of bake %s', path.name, bake)
    if uploaded:
        log.info('Failure logs of bake %s: s3://%s/%s/ (%s)', bake, BUCKET, prefix, ', '.join(uploaded))
    return uploaded


def permanent(error):
    """Errors that fail the same way on every retry (missing S3 permission, bad credentials)."""
    return isinstance(error, ClientError) and error.response.get('Error', {}).get('Code') in PERMANENT_S3


def mark_failed(s3, job, reason, detail=''):
    # Best effort: with no S3 access this fails too, and the log is the only record.
    key = f"projects/{job['projectId']}/bake/{job['bakeId']}/status.json"
    try:
        extra = {'detail': clean_detail(detail)} if detail else {}
        write_unless_canceled(s3, key, job, 'failed', reason=reason, **extra)
    except Exception:
        log.exception('Cannot record failed state for %s', job['bakeId'])


LOCK_NAME = '.scene-bake-worker.lock'


def clean_root(root):
    """Empty the work folder after a job: results live only in the project's S3 folder, and the
    model cache is shared through S3 (pipeline/model_cache_s3.py). A worker with a long-lived disk
    (Didim) filled 200 GB with old runs. Only the lock file stays."""
    root = Path(root).resolve()
    if len(root.parts) < 3:
        raise ValueError(f'refusing to clean {root}')
    for child in root.iterdir():
        if child.name == LOCK_NAME:
            continue
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


def consume_once(connection, channel, s3, run=run_bake):
    method, properties, body = channel.basic_get(queue=QUEUE, auto_ack=False)
    if method is None:
        return False
    try:
        job = parse_job(body)
    except ValueError as error:
        log.warning('Invalid scene bake delivery: %s', error)
        channel.basic_ack(delivery_tag=method.delivery_tag)
        return True
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(handle_job, s3, job, run, redelivered=bool(getattr(method, 'redelivered', False)))
            while not future.done():
                connection.process_data_events(time_limit=1)
            future.result()
    except Exception as error:
        # Requeue only errors that can pass on a later try, at most MAX_DELIVERIES times.
        # A requeued delivery starts a new Job, so a permanent error used to fail Job after Job.
        headers = getattr(properties, 'headers', None) or {}
        deliveries = int(headers.get('x-delivery-count') or 0) + 1
        retry = not permanent(error) and deliveries < MAX_DELIVERIES
        if not retry:
            reason = 's3 access denied' if permanent(error) else f'worker error {type(error).__name__}: {error}'
            log.error('Giving up on scene bake %s after %d deliveries (%s)', job['bakeId'], deliveries, reason)
            mark_failed(s3, job, 'bake_failed', reason)
        if channel.is_open:
            if retry:
                channel.basic_nack(delivery_tag=method.delivery_tag, requeue=True)
            else:
                channel.basic_ack(delivery_tag=method.delivery_tag)
        raise
    channel.basic_ack(delivery_tag=method.delivery_tag)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reserved-gpu', action='store_true', required=True)
    parser.parse_args()
    import pika

    logging.basicConfig(level=logging.INFO)
    parameters = pika.URLParameters(os.environ['BAKE_AMQP_URL'])
    if parameters.virtual_host != VHOST:
        parser.error(f'the broker must use the {VHOST} vhost (BAKE_ENV={ENV})')
    for name in ('BAKE_ENGINE_BLEND', 'BAKE_BASE_ENV', 'BLENDER_BIN', 'RENDER_REPO'):
        if not os.environ.get(name) or not Path(os.environ[name]).exists():
            parser.error(f'{name} must point to an installed file or directory')
    root = Path(os.environ['BAKE_ROOT'])
    root.mkdir(parents=True, exist_ok=True)
    with (root / LOCK_NAME).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pika.BlockingConnection(parameters) as connection:
            channel = connection.channel()
            s3 = boto3.client('s3')
            try:
                if not consume_once(connection, channel, s3):
                    log.info('No queued scene bake')
            finally:
                # Nothing of a job stays on this machine (a long-lived disk filled up with old runs).
                if os.environ.get('BAKE_KEEP_WORK') != '1':
                    clean_root(root)


if __name__ == '__main__':
    main()
