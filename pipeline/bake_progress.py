"""Local progress events. Only the queue consumer writes intermediate S3 status."""
import json
import os
import sys
from pathlib import Path


def report(stage, **fields):
    path = os.environ.get('BAKE_PROGRESS_FILE')
    if path:
        try:
            # Each event is a single append, including when page workers run in parallel.
            with open(path, 'ab', buffering=0) as stream:
                stream.write((json.dumps(dict(stage=stage, **fields)) + '\n').encode())
        except OSError:
            pass  # Progress display must not fail a bake.


def read_progress(path):
    if not path:
        return {}
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return {}

    stages, tiles = {}, {}
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue  # The last line may still be written by another process.
        stage = event.pop('stage')
        if 'tiles' in event:
            completed = tiles.setdefault(stage, set())
            completed.update(event.pop('tiles'))
            event['completed'] = len(completed)
        stages.setdefault(stage, {'state': 'running'}).update(event)
    return stages


if __name__ == '__main__':
    stage, state, *args = sys.argv[1:]
    if state == 'pages':
        groups, remaining = (value.split() for value in args)
        pages = {int(tile) for group in groups for tile in group.split(',')}
        cached = {int(tile) for group in groups if group not in remaining for tile in group.split(',')}
        report(stage, total=len(pages), tiles=sorted(cached))
    else:
        report(stage, state=state)
