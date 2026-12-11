"""Prepare reusable catalog furniture LODs before baking a scene."""

import argparse
import errno
import hashlib
import json
import os
import re
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

import boto3
from botocore.exceptions import ClientError

from bake_progress import report


BUCKETS = {'dev': 'dev-archisketch-resources', 'prod': 'archisketch-resources'}
SOURCE_HOSTS = {
    'dev-resources.archisketch.com': BUCKETS['dev'],
    'resources.archisketch.com': BUCKETS['prod'],
}
LEVELS = {'LOD0': None, 'LOD1': '0.0005', 'LOD2': '0.005'}
# Same seam rule as furn_lod.py: LOD1 and LOD2 keep the border of every UV island, texture and lightmap (a freed
# border lets a face span two islands: stretched textures, or the black gutter of the baked lightmap).
MODES = {'LOD1': '--uv-lock', 'LOD2': '--uv-lock'}
CODEC = '--codec=meshopt'
HERE = Path(__file__).resolve().parent
UV2_STEP = 'uv2-v1'
# Format of the geometry-only copy (glb_geo_only.mjs). A new format gets a new name, so old copies are never reused.
GEO_STEP = 'geo1'


def uv2_report(glb, optimizer):
    env = {**os.environ, 'EB_LOD_TOOL': str(optimizer)}
    out = subprocess.run(['node', str(HERE / 'glb_uv2.mjs'), 'check', str(glb)], env=env,
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def ensure_uv2(glb, work, optimizer):
    """Return a GLB whose every triangle primitive has TEXCOORD_1, creating it when missing."""
    before = uv2_report(glb, optimizer)
    if not before['primitives']:
        raise ValueError('source has no triangle meshes')
    if before['missing'] == 0:
        return glb
    blender = os.environ.get('EB_BLENDER')
    if not blender:
        raise ValueError('source has no TEXCOORD_1 and EB_BLENDER is not set')
    env = {**os.environ, 'EB_LOD_TOOL': str(optimizer)}
    plain, made = work / 'uv2-in.glb', work / 'uv2-out.glb'
    subprocess.run(['node', str(HERE / 'glb_uv2.mjs'), 'plain', str(glb), str(plain)], env=env,
                   check=True, capture_output=True)
    subprocess.run([blender, '-b', '--factory-startup', '--python-exit-code', '1',
                    '--python', str(HERE / 'product_uv2.py'), '--', str(plain), str(made)],
                   check=True, capture_output=True)
    after = uv2_report(made, optimizer)
    if after['missing'] or after['outOfRange']:
        raise ValueError(f'could not create a valid TEXCOORD_1: {after}')
    return made


def check_lod_uv2(path, level, expected, optimizer):
    report = uv2_report(path, optimizer)
    if report['missing'] or report['primitives'] != expected:
        raise ValueError(f'{level} lost TEXCOORD_1 or primitives: {report}, expected {expected} primitives')


def head(s3, bucket, key):
    try:
        return s3.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response['Error']['Code'] in {'404', 'NoSuchKey', 'NotFound'}:
            return None
        raise


def source_asset(url):
    source = urlsplit(url)
    key = unquote(source.path).lstrip('/')
    if (source.scheme != 'https' or source.netloc not in SOURCE_HOSTS
            or PurePosixPath(key).suffix.lower() not in {'.glb', '.gltf'}):
        raise ValueError('registered source must be a GLB or glTF on the furniture CDN')
    return SOURCE_HOSTS[source.netloc], key


def stage_source(s3, bucket, key, revision, work, optimizer):
    # Fetch the exact main file version used in the cache key.
    response = s3.get_object(Bucket=bucket, Key=key, IfMatch=revision['ETag'])
    suffix = PurePosixPath(key).suffix.lower()
    inputs = work / 'input'
    inputs.mkdir()
    original = inputs / f'source{suffix}'
    with closing(response['Body']) as body, original.open('wb') as output:
        for chunk in body.iter_chunks(chunk_size=1024 * 1024):
            output.write(chunk)
    if suffix == '.glb':
        if not has_empty_scene(json.loads(glb_json_chunk(original))):
            return original
        glb = work / 'source.glb'
        pack_source(original, glb, optimizer)
        return glb

    doc = json.loads(original.read_text(encoding='utf-8'))
    folder = PurePosixPath(key).parent
    for item in doc.get('buffers', []) + doc.get('images', []):
        uri = item.get('uri')
        if not uri or uri.startswith('data:'):
            continue
        url = urlsplit(uri)
        local = PurePosixPath(unquote(url.path))
        if (url.scheme or url.netloc or url.query or url.fragment or local.is_absolute()
                or '..' in local.parts or '\\' in str(local) or local.name in {'', original.name}):
            raise ValueError('external glTF resources must be inside the source directory')
        destination = inputs / local
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            s3.download_file(bucket, str(folder / local), str(destination))

    glb = work / 'source.glb'
    pack_source(original, glb, optimizer)
    return glb


def glb_json_chunk(path):
    """The JSON chunk of a GLB (header 12 bytes, then chunk length + type + data)."""
    with path.open('rb') as source:
        head = source.read(20)
        if len(head) < 20 or head[:4] != b'glTF' or head[16:20] != b'JSON':
            raise ValueError('source is not a GLB')
        return source.read(int.from_bytes(head[12:16], 'little')).decode('utf-8')


def has_empty_scene(doc):
    return any(not scene.get('nodes') for scene in doc.get('scenes', []))


def pack_source(source, glb, optimizer):
    """One GLB with one buffer, cleaned of what the glTF validator in geometry_glb.js rejects although
    the model itself is fine (prod 2026-11-30): scenes without nodes (Bolide Table, OLLI chairs:
    scenes [0 nodes, 1 node, 0 nodes], EMPTY_ENTITY) are removed, zero or non-unit normals (YUCCATREE,
    ACCESSOR_VECTOR3_NON_UNIT) are replaced by a face normal or normalised."""
    subprocess.run(['node', '--input-type=module', '-e', '''
import {createIO} from './src/io.js';
import {unpartition} from '@gltf-transform/functions';
const io = await createIO();
const doc = await io.read(process.argv[1]);
await doc.transform(unpartition());
const root = doc.getRoot();
const scenes = root.listScenes();
const kept = scenes.filter(scene => scene.listChildren().length > 0);
if (kept.length) {
  const current = root.getDefaultScene();
  for (const scene of scenes) if (!kept.includes(scene)) scene.dispose();
  root.setDefaultScene(current && kept.includes(current) ? current : kept[0]);
}
// Unit normals: a zero normal (YUCCATREE, 2026-11-30) fails the validator (ACCESSOR_VECTOR3_NON_UNIT).
// It gets the normal of a triangle that uses the vertex, else +Z; other vectors are normalised.
const done = new Set();
for (const mesh of root.listMeshes()) for (const prim of mesh.listPrimitives()) {
  const normal = prim.getAttribute('NORMAL'), position = prim.getAttribute('POSITION');
  if (!normal || done.has(normal)) continue;
  done.add(normal);
  const n = normal.getArray(), count = normal.getCount();
  const zero = [];
  for (let i = 0; i < count; i++) {
    const x = n[3 * i], y = n[3 * i + 1], z = n[3 * i + 2], len = Math.hypot(x, y, z);
    if (!(len > 1e-12)) zero.push(i);
    else if (Math.abs(len - 1) > 1e-6) { n[3 * i] = x / len; n[3 * i + 1] = y / len; n[3 * i + 2] = z / len; }
  }
  if (zero.length) {
    const face = new Map(), p = position.getArray(), idx = prim.getIndices()?.getArray();
    const want = new Set(zero);
    for (let t = 0; idx && t + 2 < idx.length && face.size < want.size; t += 3) {
      const [a, b, c] = [idx[t], idx[t + 1], idx[t + 2]];
      const ux = p[3*b]-p[3*a], uy = p[3*b+1]-p[3*a+1], uz = p[3*b+2]-p[3*a+2];
      const vx = p[3*c]-p[3*a], vy = p[3*c+1]-p[3*a+1], vz = p[3*c+2]-p[3*a+2];
      const cx = uy*vz-uz*vy, cy = uz*vx-ux*vz, cz = ux*vy-uy*vx, l = Math.hypot(cx, cy, cz);
      if (!(l > 1e-12)) continue;
      for (const v of [a, b, c]) if (want.has(v) && !face.has(v)) face.set(v, [cx / l, cy / l, cz / l]);
    }
    for (const i of zero) { const [x, y, z] = face.get(i) || [0, 0, 1]; n[3*i] = x; n[3*i+1] = y; n[3*i+2] = z; }
  }
  normal.setArray(n);
}
await io.write(process.argv[2], doc);
''', str(source), str(glb)], cwd=optimizer, check=True, capture_output=True)


def optimizer_version(optimizer):
    files = sorted((optimizer / 'src').glob('*.js'))
    files += [optimizer / 'scripts/geometry_glb.js', optimizer / 'package-lock.json']
    digest = hashlib.sha256()
    for path in files:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prepare_product(s3, target, product, url, optimizer, tool_version, scratch):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', product):
        raise ValueError('invalid product ID')
    source, key = source_asset(url)
    revision = head(s3, source, key)
    if revision is None:
        raise FileNotFoundError('registered source is missing from S3')
    # Registered render folders are versioned. The source key and ETag invalidate the set on updates.
    version = hashlib.sha256(json.dumps([source, key, revision['ETag'], revision.get('VersionId'),
                                        tool_version, LEVELS, MODES, CODEC, UV2_STEP]).encode()).hexdigest()
    keys = {level: f'modelings/{product}/LOD/{level}/{version}.glb' for level in LEVELS}
    cached = {level: head(s3, target, name) for level, name in keys.items()}
    missing = [level for level, obj in cached.items() if obj is None]
    # A model the LOD tool cannot take (geometry_glb.js: 'Requires indexed triangles ...') failed again on every bake:
    # prod Aupe1U1UQF 2026-12-11, 3 products, 330 s of the product LOD step for 0 new LODs. The failure is stored
    # for this exact source + tool version; a new upload or a tool change makes a new version and tries again.
    failed_key = f'modelings/{product}/LOD/failed/{version}.json'
    if missing and head(s3, target, failed_key) is not None:
        raise KnownFailure('LOD tool failed on this source before (cached)')
    if missing and cached['LOD0'] is None:
        # Seconds instead of minutes: read only the source's glTF JSON and ask the LOD tool's own input rules first.
        # A source it cannot take is stored as failed before any download, glTF pack or Blender UV2 run.
        reason = precheck_source(s3, source, key, revision)
        if reason:
            _store_failure(s3, target, failed_key, f'precheck: {reason}')
            raise KnownFailure(f'LOD tool cannot take this source ({reason})')
    if missing:
        try:
            _make_levels(s3, target, keys, cached, missing, source, key, revision, optimizer, scratch, version)
        except (subprocess.CalledProcessError, ValueError) as exc:
            if not out_of_memory(exc):
                _store_failure(s3, target, failed_key, describe(exc))
            raise
    return {'version': version, 'reused': [level for level in LEVELS if level not in missing],
            'models': {level: f's3://{target}/{name}' for level, name in keys.items()},
            'geometry': geometry_copies(s3, target, product, keys, version, optimizer, scratch)}


def put_once(s3, target, name, path, version):
    """Publish an immutable object; a copy another worker stored first wins."""
    with path.open('rb') as stream:
        try:
            s3.put_object(Bucket=target, Key=name, Body=stream, ContentType='model/gltf-binary',
                          IfNoneMatch='*', Metadata={'source-version': version})
        except ClientError as exc:
            if exc.response['ResponseMetadata']['HTTPStatusCode'] not in {409, 412}:
                raise
            if head(s3, target, name) is None:
                raise


def geometry_copies(s3, target, product, keys, version, optimizer, scratch):
    """The geometry-only copy of each level (<version>.<GEO_STEP>.glb, glb_geo_only.mjs): no textures, materials by
    name only, quantized. The editor and the viewers put the KTX2 materials of the editor asset they already loaded
    on it, so a LOD costs its geometry only and keeps the KTX2 textures. The bake never reads it.

    Best effort, after the levels are published: any failure (S3, network, converter, disk) only drops that level
    from the result, and the viewers then load the full level. The copy is always made from the STORED level, so it
    matches the level even when another worker won the upload race."""
    out = {}
    try:
        with tempfile.TemporaryDirectory(prefix='product-lod-geo-', dir=scratch) as tmp:
            work = Path(tmp).resolve()
            for level, name in keys.items():
                geo_key = f'{name[:-len(".glb")]}.{GEO_STEP}.glb'
                try:
                    if head(s3, target, geo_key) is None:
                        stored, geo = work / f'{level.lower()}.glb', work / f'{level.lower()}.{GEO_STEP}.glb'
                        s3.download_file(target, name, str(stored))
                        subprocess.run(['node', str(HERE / 'glb_geo_only.mjs'), str(stored), str(geo)],
                                       env={**os.environ, 'EB_LOD_TOOL': str(optimizer)}, check=True, capture_output=True)
                        put_once(s3, target, geo_key, geo, version)
                    out[level] = f's3://{target}/{geo_key}'
                except Exception as exc:   # noqa: BLE001 - never let the optional copy stop the levels or the bake
                    detail = getattr(exc, 'stderr', None)
                    detail = detail.decode(errors='replace').strip().splitlines()[:2] if detail else repr(exc)
                    print(f'Product LOD geometry copy skipped: {product} {level}: {detail}', flush=True)
    except Exception as exc:   # noqa: BLE001 - e.g. the scratch directory
        print(f'Product LOD geometry copies skipped: {product}: {exc!r}', flush=True)
    return out


class KnownFailure(ValueError):
    pass


def _store_failure(s3, target, failed_key, error):
    try:
        s3.put_object(Bucket=target, Key=failed_key, ContentType='application/json',
                      Body=json.dumps({'error': error[:500]}).encode())
    except ClientError:
        pass   # only a skip shortcut: the bake goes on with the original asset either way


def source_json(s3, bucket, key, revision):
    """The glTF JSON of the source: a .gltf file is the JSON, a GLB only its JSON chunk (two ranged reads)."""
    def read(first, last):
        response = s3.get_object(Bucket=bucket, Key=key, IfMatch=revision['ETag'], Range=f'bytes={first}-{last}')
        with closing(response['Body']) as body:
            return body.read()
    if PurePosixPath(key).suffix.lower() == '.gltf':
        return json.loads(read(0, revision.get('ContentLength', 1 << 30)).decode('utf-8'))
    head_bytes = read(0, 19)
    if len(head_bytes) < 20 or head_bytes[:4] != b'glTF' or head_bytes[16:20] != b'JSON':
        raise ValueError('source is not a GLB')
    length = int.from_bytes(head_bytes[12:16], 'little')
    return json.loads(read(20, 19 + length).decode('utf-8'))


def tool_rejects(doc, uv2_by_blender):
    """Why geometry_glb.js would throw on this model, or ''. Same rules as its input checks ('Requires a
    self-contained, rigid GLB', 'Requires indexed triangles with independent float attributes and no shape keys').
    A model without TEXCOORD_1 is re-exported by Blender first (product_uv2.py): that writes indexed float
    triangles, but keeps shape keys, skins, animations and accessors shared between primitives (prod
    XWxHVJfFD65ACC5A1B1498F 2026-12-11: index accessors 3 and 27 used twice, still 2 shared after Blender)."""
    if doc.get('animations') or doc.get('skins'):
        return 'animation or skin'
    prims = [prim for mesh in doc.get('meshes', []) for prim in mesh.get('primitives', [])]
    if any(prim.get('targets') for prim in prims):
        return 'shape keys'
    ids = [i for prim in prims for i in [prim.get('indices'), *prim.get('attributes', {}).values()] if i is not None]
    if len(set(ids)) != len(ids):
        return 'primitives share accessors'
    if uv2_by_blender:
        return ''
    accessors = doc.get('accessors', [])
    if any(prim.get('indices') is None for prim in prims):
        return 'triangles without indices'
    if any((prim.get('mode', 4)) != 4 for prim in prims):
        return 'lines or points'
    for prim in prims:
        for name, i in prim.get('attributes', {}).items():
            acc = accessors[i] if i < len(accessors) else {}
            if acc.get('sparse'):
                return 'sparse accessor'
            ok_color = name.startswith('COLOR_') and acc.get('normalized') is not False and acc.get('componentType') in (5121, 5123)
            if acc.get('componentType') != 5126 and not ok_color:
                return f'{name} is not float'
    return ''


def precheck_source(s3, bucket, key, revision):
    """'' when the LOD tool can take the source, else the reason. Never fails the product on its own: an unread
    JSON returns '' and the normal path decides."""
    try:
        doc = source_json(s3, bucket, key, revision)
    except (ClientError, ValueError, OSError):
        return ''
    prims = [prim for mesh in doc.get('meshes', []) for prim in mesh.get('primitives', [])]
    if not prims:
        return ''
    uv2_by_blender = any('TEXCOORD_1' not in prim.get('attributes', {}) for prim in prims if prim.get('mode', 4) == 4)
    return tool_rejects(doc, uv2_by_blender)


def _make_levels(s3, target, keys, cached, missing, source, key, revision, optimizer, scratch, version):
    """Build and store the missing levels (LOD0 from the source, LOD1 / LOD2 from LOD0)."""
    with tempfile.TemporaryDirectory(prefix='product-lod-', dir=scratch) as tmp:
        work = Path(tmp).resolve()
        if cached['LOD0'] is not None:
            # Reuse the stored LOD0 so LOD1/LOD2 share its generated UV2.
            lod0 = work / 'lod0.glb'
            s3.download_file(target, keys['LOD0'], str(lod0))
        else:
            lod0 = ensure_uv2(stage_source(s3, source, key, revision, work, optimizer), work, optimizer)
        expected = uv2_report(lod0, optimizer)['primitives']
        for level in missing:
            if LEVELS[level] is None:
                continue
            # One run per level: the seam mode applies to the whole run.
            subprocess.run(['node', str(optimizer / 'scripts/geometry_glb.js'), str(lod0),
                            str(work / level.lower()), LEVELS[level], CODEC, MODES[level], '--absolute-error'],
                           cwd=optimizer, check=True, capture_output=True)
        def level_path(level):
            error = LEVELS[level]
            return lod0 if error is None else work / f'{level.lower()}.{round(float(error) * 1e6)}ppm.glb'
        for level in missing:
            # Never publish a level without the lightmap UV channel.
            check_lod_uv2(level_path(level), level, expected, optimizer)
        for level in missing:
            put_once(s3, target, keys[level], level_path(level), version)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('environment', choices=BUCKETS)
    parser.add_argument('sources', type=Path, help='JSON mapping product ID to registered render asset URL')
    parser.add_argument('report', type=Path)
    parser.add_argument('--allow-prod-write', action='store_true')
    args = parser.parse_args()
    if args.environment == 'prod' and not args.allow_prod_write:
        parser.error('production writes require --allow-prod-write')

    sources = json.loads(args.sources.read_text(encoding='utf-8'))
    optimizer = Path(os.environ.get('EB_LOD_TOOL', Path.home() / '.local/webopt/glb-lod-optimizer')).resolve()
    tool_version = optimizer_version(optimizer)
    s3 = boto3.client('s3')   # low-level clients are thread safe

    def prepare(product, url):
        return prepare_product(s3, BUCKETS[args.environment], product, url, optimizer, tool_version, args.report.parent)

    workers = lod_workers()
    started = time.monotonic()
    total = len(sources)
    report('lod', total=total, completed=0)
    results = prepare_all(sources, prepare, workers, on_progress=lambda completed: report('lod', completed=completed))
    args.report.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    report('lod', state='done')
    print(f'Product LOD: {sum("models" in item for item in results.values())}/{len(sources)} ready '
          f'({workers} at a time, {time.monotonic() - started:.0f}s)', flush=True)


# ---- several products at a time, within the container's memory ------------------------------------------
# One product is a chain of subprocesses (glTF pack, Blender UV2 when TEXCOORD_1 is missing, one geometry_glb.js
# per LOD level), so products run in threads that wait on their own subprocesses. The count is the smallest of
# EB_LOD_WORKERS (default 3), half the CPUs and the free memory / EB_LOD_JOB_GB (default 4 GB per product).
# A product whose tool was killed for memory (SIGKILL / exit 137, MemoryError, ENOMEM) is tried once more alone
# after the others; any other error is final, as before (the bake then uses the original render asset).

def _read_int(path):
    try:
        text = Path(path).read_text().strip().split()[0]
        return None if text == 'max' else int(text)
    except (OSError, ValueError, IndexError):
        return None


def available_memory():
    """Bytes this process may still use: the cgroup limit minus usage (v2, else v1), capped by MemAvailable."""
    free = []
    for limit, used in (('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),
                        ('/sys/fs/cgroup/memory/memory.limit_in_bytes', '/sys/fs/cgroup/memory/memory.usage_in_bytes')):
        total, current = _read_int(limit), _read_int(used)
        if total and current is not None and total < 1 << 60:
            free.append(total - current)
            break
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                free.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError):
        pass
    return min(free) if free else None


def cpu_count():
    quota = Path('/sys/fs/cgroup/cpu.max')
    try:
        q, period = quota.read_text().split()
        if q != 'max':
            return max(1, int(int(q) / int(period)))
    except (OSError, ValueError):
        pass
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)


_MEASURE = object()


def lod_workers(free=_MEASURE, cpus=_MEASURE):
    """free=None means the memory could not be read: one product at a time."""
    cap = max(1, int(os.environ.get('EB_LOD_WORKERS', '3')))
    job = float(os.environ.get('EB_LOD_JOB_GB', '4')) * (1 << 30)
    free = available_memory() if free is _MEASURE else free
    cpus = cpu_count() if cpus is _MEASURE else cpus
    by_memory = int(free // job) if free else 1
    return max(1, min(cap, by_memory, max(1, cpus // 2)))


def out_of_memory(exc):
    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, subprocess.CalledProcessError):
        return exc.returncode in (-signal.SIGKILL, 128 + signal.SIGKILL)
    return isinstance(exc, OSError) and exc.errno == errno.ENOMEM


def describe(exc):
    if isinstance(exc, ClientError):
        return exc.response['Error']['Code']
    if isinstance(exc, subprocess.CalledProcessError):
        lines = (exc.stderr or b'').decode(errors='replace').strip().splitlines()[:4]
        return '\n'.join(lines) or f'LOD tool exited {exc.returncode}'
    return str(exc)


FAILURES = (ClientError, OSError, ValueError, MemoryError, subprocess.CalledProcessError)


def prepare_all(sources, prepare, workers, on_progress=lambda count: None):
    """{product: result or {'error': ...}} in the order of sources. A missing catalog cache must not
    prevent baking with the original render asset, so errors are recorded, not raised."""
    results, retry = {}, set()

    def one(product, url):
        try:
            return product, prepare(product, url), None
        except FAILURES as exc:
            return product, None, exc

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(one, product, url) for product, url in sources.items()]
        for future in as_completed(futures):
            product, result, exc = future.result()
            if exc is None:
                results[product] = result
            elif workers > 1 and out_of_memory(exc):
                retry.add(product)
                continue
            else:
                results[product] = {'error': describe(exc)}
                print(f'Product LOD skipped: {product}: {results[product]["error"]}', flush=True)
            on_progress(len(results))
    for product in (product for product in sources if product in retry):
        print(f'Product LOD retry alone (memory): {product}', flush=True)
        _, result, exc = one(product, sources[product])
        results[product] = result if exc is None else {'error': describe(exc)}
        if exc is not None:
            print(f'Product LOD skipped: {product}: {results[product]["error"]}', flush=True)
        on_progress(len(results))
    return {product: results[product] for product in sources}


if __name__ == '__main__':
    main()
