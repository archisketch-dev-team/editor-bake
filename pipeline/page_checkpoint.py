"""Verify saved furniture bake work without reading gigabytes of EXR pixels on a retry."""
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


def signatures(files):
    result = {}
    for path in files:
        st = path.stat()
        if not st.st_size:
            raise ValueError(f'Empty bake output: {path}')
        result[str(path)] = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]
    return result


def save(marker, key, files):
    data = [key, signatures(files)]
    marker.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', dir=marker.parent, delete=False) as tmp:
        json.dump(data, tmp)
    os.replace(tmp.name, marker)


def valid(marker, key, files):
    try:
        return json.loads(marker.read_text()) == [key, signatures(files)]
    except (OSError, ValueError):
        return False


def group_files(state, setup, raw, tiles):
    # Combined furniture groups produce both a front EXR and its back (+3 UDIM rows).
    tiles = sorted(set(tiles))
    name = '-'.join(map(str, tiles))
    files = [raw / f'Furniture_High_combined.{n}.exr' for t in tiles for n in (t, t + 30)]
    return state / f'group-{name}.json', [setup, *files]


if __name__ == '__main__':
    action, directory, key, source, setup, raw, log, *groups = sys.argv[1:]
    directory, setup, raw = Path(directory), Path(setup), Path(raw)
    if action in ('pending', 'save-complete'):
        remaining = []
        for group in groups:
            marker, files = group_files(directory, setup, raw, map(int, group.split(',')))
            if not valid(marker, key, files):
                remaining.append(group)
        if action == 'pending':
            print(' '.join(remaining))
            sys.exit(0)
        if remaining or not groups:
            sys.exit(f'Incomplete furniture pages: {remaining}')
    operation, stage = action.split('-')
    if operation not in ('check', 'save') or stage not in ('setup', 'complete'):
        raise ValueError(action)
    files = [Path(source), setup, Path(log), *raw.glob('Furniture_High_alpha.*.png')]
    if stage == 'complete':
        files.extend(raw.glob('Furniture_High_combined.*.exr'))
    marker = directory / (stage + '.json')
    if operation == 'check':
        sys.exit(0 if valid(marker, key, files) else 1)
    save(marker, key, files)
