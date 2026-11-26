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
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError


QUEUE = 'scene-bake'
ENVIRONMENTS = {'dev': ('/dev-render', 'dev-archisketch-resources'),
                'prod': ('/prod-render', 'archisketch-resources')}
ENV = os.environ.get('BAKE_ENV') or 'dev'
if ENV not in ENVIRONMENTS:
    raise SystemExit(f'BAKE_ENV must be one of {", ".join(ENVIRONMENTS)}')
VHOST = os.environ.get('BAKE_VHOST') or ENVIRONMENTS[ENV][0]
BUCKET = os.environ.get('BAKE_BUCKET') or ENVIRONMENTS[ENV][1]
RUNNER = Path(__file__).with_name('bake_project.sh').resolve()
JOB_FIELDS = ('projectId', 'floorplanId', 'bakeId', 'renderUuid')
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
        pattern = r'[A-Za-z0-9-]{8,64}' if field == 'renderUuid' else r'[A-Za-z0-9_-]{1,64}'
        if not isinstance(value, str) or not re.fullmatch(pattern, value):
            raise ValueError(f'invalid {field}')
    return {field: job[field] for field in JOB_FIELDS}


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


def run_bake(job):
    env = dict(os.environ, BAKE_JOB_ID=job['bakeId'], BAKE_EXPECTED_FLOORPLAN=job['floorplanId'])
    env['PATH'] = str(Path(sys.executable).parent) + os.pathsep + env.get('PATH', os.defpath)
    # Do not pass broker credentials to Blender or the asset tools.
    env.pop('BAKE_AMQP_URL', None)
    args = [str(RUNNER), ENV, job['projectId'], job['renderUuid'], job['bakeId']]
    with subprocess.Popen(args, env=env, start_new_session=True) as process:
        try:
            return process.wait(timeout=MAX_JOB_SECONDS)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                raise subprocess.TimeoutExpired(args, MAX_JOB_SECONDS) from None
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise


def handle_job(s3, job, run=run_bake):
    key = f"projects/{job['projectId']}/bake/{job['bakeId']}/status.json"
    while True:
        current, etag = read_status(s3, key)
        if current.get('state') in {'optimized_ready', 'failed'}:
            return  # terminal delivery already handled; a new attempt uses a new bakeId
        if current.get('claimUntil', 0) > time.time():
            time.sleep(10)
            continue
        try:
            claim = set_status(s3, key, job, 'baking', previous_etag=etag, claimUntil=time.time() + CLAIM_SECONDS)
            break
        except ClientError as error:
            if error.response['Error']['Code'] not in {'PreconditionFailed', 'ConditionalRequestConflict', '409', '412'}:
                raise
    try:
        exit_code = run(job)
    except subprocess.TimeoutExpired:
        exit_code = 124
    except OSError:
        log.exception('Cannot start scene bake %s', job['bakeId'])
        exit_code = 126
    status, _ = read_status(s3, key)
    if status.get('state') == 'optimized_ready':
        return
    reason = {65: 'source_floorplan_mismatch', 66: 'enterprise_not_allowed', 124: 'bake_timeout', 126: 'worker_start_failed'}
    set_status(s3, key, job, 'failed', previous_etag=claim, reason=reason.get(exit_code, 'bake_failed'))
    log.error('Bake %s failed (exit %s)', job['bakeId'], exit_code)


def permanent(error):
    """Errors that fail the same way on every retry (missing S3 permission, bad credentials)."""
    return isinstance(error, ClientError) and error.response.get('Error', {}).get('Code') in PERMANENT_S3


def mark_failed(s3, job, reason):
    # Best effort: with no S3 access this fails too, and the log is the only record.
    key = f"projects/{job['projectId']}/bake/{job['bakeId']}/status.json"
    try:
        _, etag = read_status(s3, key)
        set_status(s3, key, job, 'failed', previous_etag=etag, reason=reason)
    except Exception:
        log.exception('Cannot record failed state for %s', job['bakeId'])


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
            future = executor.submit(handle_job, s3, job, run)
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
            reason = 's3_access_denied' if permanent(error) else 'worker_error'
            log.error('Giving up on scene bake %s after %d deliveries (%s)', job['bakeId'], deliveries, reason)
            mark_failed(s3, job, reason)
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
    with (root / '.scene-bake-worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pika.BlockingConnection(parameters) as connection:
            channel = connection.channel()
            s3 = boto3.client('s3')
            if not consume_once(connection, channel, s3):
                log.info('No queued scene bake')


if __name__ == '__main__':
    main()
