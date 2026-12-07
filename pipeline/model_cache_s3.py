"""Shared S3 copy of the furn_lm model cache (<key>.blend + <key>.json).

A queue worker starts with an empty disk (L4: emptyDir), so the per-model clean-up + UV2 work
would be redone on every bake. furn_lm.py runs this once with the system python (boto3) and
talks to it over stdin/stdout, one line per request:
  get <key>  -> 'hit' after writing <dir>/<key>.blend and .json, else 'miss'
  put <key>  -> 'ok' after uploading both (the json last: it marks a complete entry)
Any failure answers 'err <reason>'; the caller then works as if there were no shared cache.

The LOD0 cache of glb-lod-optimizer build_reduced_blend.py uses the same helper (run_pipeline.sh, prefix
<model cache>/lod0, REDUCE_CACHE_SHARED) with --optional-blend: a mesh kept as uploaded stores only its json
record, and a reduction for the placed budget is stored under 'budget-<key>'.
"""
import re
import sys
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

KEY = re.compile(r'(budget-)?[0-9a-f]{40}')
MISSING = {'404', 'NoSuchKey', 'NotFound'}


def main():
    bucket, prefix, folder, write = sys.argv[1], sys.argv[2].strip('/'), Path(sys.argv[3]), sys.argv[4] == '1'
    optional_blend = '--optional-blend' in sys.argv[5:]
    s3 = boto3.client('s3')
    for line in sys.stdin:
        op, _, key = line.strip().partition(' ')
        try:
            if not KEY.fullmatch(key):
                raise ValueError('bad key')
            names = [f'{key}.blend', f'{key}.json']
            if op == 'get':
                try:
                    s3.head_object(Bucket=bucket, Key=f'{prefix}/{names[1]}')
                except ClientError as error:
                    if error.response['Error']['Code'] in MISSING:
                        print('miss', flush=True)
                        continue
                    raise
                folder.mkdir(parents=True, exist_ok=True)
                for name in names:
                    tmp = folder / f'{name}.s3tmp'
                    try:
                        s3.download_file(bucket, f'{prefix}/{name}', str(tmp))
                    except ClientError as error:
                        if name == names[0] and optional_blend and error.response['Error']['Code'] in MISSING:
                            continue   # a json-only record (LOD0: mesh kept as uploaded)
                        raise
                    tmp.replace(folder / name)
                print('hit', flush=True)
            elif op == 'put' and write:
                for name in names:
                    if name == names[0] and optional_blend and not (folder / name).exists():
                        continue
                    s3.upload_file(str(folder / name), bucket, f'{prefix}/{name}')
                print('ok', flush=True)
            else:
                print('err not allowed', flush=True)
        except Exception as error:   # the shared cache must never fail a bake
            print('err ' + str(error).replace('\n', ' ')[:200], flush=True)


if __name__ == '__main__':
    main()
