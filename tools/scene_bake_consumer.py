"""Consume one dev scene-bake delivery on a GPU reserved for baking."""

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
VHOST = '/dev-render'
BUCKET = 'dev-archisketch-resources'
RUNNER = Path(__file__).with_name('bake_project.sh').resolve()
JOB_FIELDS = ('projectId', 'floorplanId', 'bakeId', 'renderUuid')
MAX_JOB_SECONDS = 6600
CLAIM_SECONDS = 7000
log = logging.getLogger(__name__)


def parse_job(body):
    job = json.loads(body)
    if not isinstance(job, dict) or job.get('env') != 'dev':
        raise ValueError('only dev bake requests are accepted')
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
    args = [str(RUNNER), 'dev', job['projectId'], job['renderUuid'], job['bakeId']]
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
    key = f"bake/{job['projectId']}/{job['bakeId']}/status.json"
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
    reason = {65: 'source_floorplan_mismatch', 124: 'bake_timeout', 126: 'worker_start_failed'}
    set_status(s3, key, job, 'failed', previous_etag=claim, reason=reason.get(exit_code, 'bake_failed'))
    log.error('Bake %s failed (exit %s)', job['bakeId'], exit_code)


def consume_once(connection, channel, s3, run=run_bake):
    method, _, body = channel.basic_get(queue=QUEUE, auto_ack=False)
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
    except Exception:
        if channel.is_open:
            channel.basic_nack(delivery_tag=method.delivery_tag, requeue=True)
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
        parser.error('the broker must use the /dev-render vhost')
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
