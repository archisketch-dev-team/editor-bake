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
# LOD v2 (glb-lod-optimizer scripts/lod_v2.js, 2026-12-11): a triangle target AND a physical error cap in mm (the
# model's units are detected, render models are mostly mm). The v1 levels ('0.0005' / '0.005' with --uv-lock) were
# metres on mm models, i.e. 0.5 / 5 micrometres, and locked every UV2 seam: LOD1/LOD2 kept ~99% of the triangles.
#   LOD1 / LOD2 share LOD0's UV2 and lightmap: UV2 island borders are protected, vertices are not moved. They are
#   stored WITHOUT textures (glb_geo_only.mjs --no-quantize): a reader takes the textures of LOD0's material of the
#   same name. MODES 'lod-v2-notex' makes this a new version, so no textured LOD1 / LOD2 is mixed in. The editor
#   and viewers use the same three files: separate editor levels (E1 / E2, no UV2) were dropped to keep the stored
#   data small (2026-12-11, at most LOD0-LOD2 per model).
# normal_gain: weight of the shading error; higher keeps the shading closer at the cost of fewer removed triangles
# (chair 026a: 300 -> LOD1 37% at 5.5 deg p99; 100 -> LOD2 22%).
# drop_mm / drop_rel (lod_v2.js --drop-small-mm / --drop-small-rel, 2026-12-18): parts smaller than drop_mm and than
# drop_rel of the model diagonal (bolts, screws, washers) are left out of LOD1 / LOD2, unless they are more than 3% of
# the model surface (bead chandeliers). A 28 mm handle stays (2026-12-11 chair 026a).
LEVELS = {'LOD0': None,
          'LOD1': {'mode': 'bake', 'ratio': 0.35, 'error_mm': 2, 'normal_tol': 0.3, 'normal_gain': 300,
                   'drop_mm': 15, 'drop_rel': 0.02},
          'LOD2': {'mode': 'bake', 'ratio': 0.10, 'error_mm': 6, 'normal_tol': 0.3, 'normal_gain': 100,
                   'drop_mm': 25, 'drop_rel': 0.03}}
MODES = 'lod-v2-notex'
CODEC = '--codec=meshopt'
HERE = Path(__file__).resolve().parent
# uv2-v2: a fragmented UV2 (glb_uv2.mjs 'fragmented') is re-unwrapped on welded topology (product_uv2.py
# EB_UV2_RECHART). New name, so no lightmap or cache of the old UV2 is reused.
UV2_STEP = 'uv2-v2'
# Format of the geometry-only copy (glb_geo_only.mjs). A new format gets a new name, so old copies are never reused.
GEO_STEP = 'geo1'
# The editor's geometry levels are made from the EDITOR model itself (editorAsset), not from the render model:
# the editor puts its own materials on a level by material name, and the two models are separate files that can
# differ (prod 2026-12-18, a cabinet: render model of 2022, editor model made in 2026-03 from a 2024 re-upload;
# the editor's white material went on a grey part, and the cabinet turned white when it was not selected).
# Made from the editor model, a level has the editor's materials, same names, same order. A level that keeps more
# than EDITOR_KEEP_SHARE of the triangles is not stored (the lightweight editor models are often near their floor).
EDITOR_GEO_STEP = 'ed2'
EDITOR_KEEP_SHARE = 0.75
# A model of HEAVY_TRIANGLES or more gets a REDUCED LOD0 (2026-12-28), one copy for the renderer and one for the
# editor: down to HEAVY_TARGET triangles, never more than error_mm off the shape, no part dropped. The catalog LOD0
# above stays the uploaded mesh (LOD1 / LOD2 and the lightmap UV2 are made from it, and a scene bake reduces its heavy
# meshes itself). A copy still over HEAVY_TRIANGLES is forced under it (user decision 2026-12-28, see reduce_heavy);
# one that stays over it and keeps more than EDITOR_KEEP_SHARE is not stored and the uploaded model is used.
HEAVY_TRIANGLES = 200_000
HEAVY_TARGET = 100_000
HEAVY_LOD0 = {'mode': 'bake', 'error_mm': 1, 'normal_tol': 0.3, 'normal_gain': 300}
# Part of the render copy's name. A change of how it is made needs a new value here AND in render-package-fast
# common/util/blend_asset_source.py HEAVY_STEP.
HEAVY_STEP = 'h1'
# How a model over the limit is forced under it. Only adds copies where there was none, so the copies' names keep
# HEAVY_STEP; it is part of the editor levels' version and of the index ('heavyStep'), and render-package-fast
# modeling/util/product_lod_after_upload.py HEAVY_FORCE queues heavy models whose index has another value once more.
HEAVY_FORCE = 'f1'
HEAVY_FORCE_MM = (2, 3)      # larger error caps of lod_v2.js, one after the other, while the model stays over the limit
HEAVY_DROP_MM = 15           # forced only: a loose part under this size (screw, washer) may go
# The RENDER copy is held to a lower limit than the editor model (user decision 2026-12-29: no model needs more than
# 100,000 triangles). Still over it, lod_v2.js gets larger error caps and Blender's decimate is the last resort, so
# a copy is stored only when heavy_check.py draws it like the source. The margin lets a result just over the target
# count. 2026-12-29, 31,000 prod models: about 1 in 20 copies drew differently and was not stored.
RENDER_HEAVY_TRIANGLES = 101_000
RENDER_HEAVY_FORCE_MM = (8, 20, 50)


# LOD1 / LOD2 of a heavy model that lod_v2.js leaves over EDITOR_KEEP_SHARE (2026-12-28, a chair of 249,978
# triangles: 98% / 97% left, 28 copies of one material mixed triangle by triangle, so every primitive is crumbs):
# share of the source's triangles and error caps (mm) for glb_force_lod0.mjs, which reduces the surface as one.
# Only a model shape_reducible() picks gets them, and only its names say so: every other stored name stays.
HEAVY_LEVELS = {'LOD1': (0.35, '2,3,4,6'), 'LOD2': (0.24, '2.5,3,4,6,10')}   # 19.6% showed the black frame through the seat cords


def shape_reducible(s3, bucket, key, revision):
    """True when heavy_level may reduce this model, from its glTF JSON alone, so its LOD1 / LOD2 / editor names can
    differ from those already stored: heavy, one vertex per corner (every triangle its own island), many copies of at
    most 8 materials, no normal map. Unreadable = False: the names stay."""
    try:
        doc = source_json(s3, bucket, key, revision)
        prims = [p for m in doc['meshes'] for p in m['primitives']]
        counts = [doc['accessors'][p['attributes']['POSITION']]['count'] for p in prims]
        triangles = triangle_count(doc)
        materials = doc.get('materials', [])
        looks = {json.dumps([m.get('pbrMetallicRoughness', {}).get(k) for k in
                             ('baseColorFactor', 'metallicFactor', 'roughnessFactor')] + [m.get('alphaMode')])
                 for m in materials}
        return (triangles >= HEAVY_TRIANGLES and sum(counts) >= 2.9 * triangles and len(looks) <= 8
                and len(looks) * 4 <= len(prims) and not any('normalTexture' in m for m in materials))
    except Exception:   # noqa: BLE001 - only picks the models that are reduced by shape
        return False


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
    # A UV2 split into tiny islands (one per face on SketchUp-style models) is re-unwrapped too: a LOD cannot cross
    # an island border, so such a UV2 keeps LOD1/LOD2 near the full triangle count.
    rechart = before.get('fragmented', 0) > 0
    if before['missing'] == 0 and not rechart:
        return glb
    blender = os.environ.get('EB_BLENDER')
    if not blender:
        raise ValueError('source has no TEXCOORD_1 and EB_BLENDER is not set')
    # EB_UV_NOMINAL_TEX: a model with too many charts for the margin packs in seconds (auto_chart.margin_tex)
    env = {**os.environ, 'EB_LOD_TOOL': str(optimizer), 'EB_UV2_RECHART': '1' if rechart else '0',
           'EB_UV_NOMINAL_TEX': '1'}
    plain, made = work / 'uv2-in.glb', work / 'uv2-out.glb'
    subprocess.run(['node', str(HERE / 'glb_uv2.mjs'), 'plain', str(glb), str(plain)], env=env,
                   check=True, capture_output=True)
    def unwrap(env):
        subprocess.run([blender, '-b', '--factory-startup', '--python-exit-code', '1',
                        '--python', str(HERE / 'product_uv2.py'), '--', str(plain), str(made)],
                       check=True, capture_output=True, env=env)
        return uv2_report(made, optimizer)
    after = unwrap(env)
    if after.get('fragmented', 0) and not rechart:
        # A UV2 copied from a fragmented UV0 is just as fragmented: unwrap again on welded topology.
        after = unwrap({**env, 'EB_UV2_RECHART': '1'})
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
            or PurePosixPath(key).suffix.lower() not in {'.glb', '.gltf', '.json'}):
        raise ValueError('registered source must be a GLB, glTF or three.js JSON on the furniture CDN')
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
    if suffix == '.json':
        # An old three.js JSON model (three_legacy_glb.py): its maps lie next to it, by plain file name.
        from three_legacy_glb import convert, ungzip
        folder = PurePosixPath(key).parent

        def read(name):
            local = PurePosixPath(name)
            if len(local.parts) != 1 or local.name in {'', '.', '..'} or '\\' in name:
                raise ValueError(f'texture {name!r} is not next to the model')
            response = s3.get_object(Bucket=bucket, Key=str(folder / local))
            with closing(response['Body']) as body:
                return body.read()
        converted = work / 'converted.glb'
        converted.write_bytes(convert(json.loads(ungzip(original.read_bytes())), read=read))
        glb = work / 'source.glb'
        pack_source(converted, glb, optimizer)
        return glb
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
    the model itself is fine (prod 2026-11-30): CMYK JPEG textures become sRGB (2026-12-17), scenes without nodes (Bolide Table, OLLI chairs:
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
// CMYK JPEG textures (prod 2026-12-17: modelings ce43398d..., 7dcc1e02..., 150 px swatches) fail the validator
// (IMAGE_DATA_INVALID "Invalid number of JPEG color channels"); browsers show them, so they become sRGB JPEGs.
const sharp = (await import('sharp')).default;
for (const texture of root.listTextures()) {
  const image = texture.getImage();
  if (texture.getMimeType() !== 'image/jpeg' || !image) continue;
  if ((await sharp(image).metadata()).space !== 'cmyk') continue;
  texture.setImage(new Uint8Array(await sharp(image).toColourspace('srgb').jpeg({quality: 95}).toBuffer()));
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


# product_uv2.py revisions that make the same LOD0 for every model the older revision could already take.
# 2026-12-24: a model without any UV layer (SketchUp exports) no longer fails; every other output is unchanged.
SAME_LOD0 = {'447742eafd16cffa05b06c4344852476ca664881a838876bc5d65b169026d87e':
             '0d8ba76c4f2685be5090ced55afb1bcae983e7593a49a9b363e96f0ba3b9a61a'}


def lod0_tool_version(optimizer):
    """What LOD0 is made with (pack, UV2 check and Blender unwrap), not lod_v2.js: a change of the LOD1/LOD2 tool must
    not throw away every stored LOD0 and run the Blender UV2 again (2026-12-18). Missing files count as empty."""
    digest = hashlib.sha256()
    for path in (HERE / 'glb_uv2.mjs', HERE / 'product_uv2.py', optimizer / 'src/io.js', optimizer / 'package-lock.json'):
        value = hashlib.sha256(path.read_bytes() if path.is_file() else b'').hexdigest()
        digest.update(bytes.fromhex(SAME_LOD0.get(value, value)))
    return digest.hexdigest()


def legacy_tool_version():
    return hashlib.sha256((HERE / 'three_legacy_glb.py').read_bytes()).hexdigest()


def optimizer_version(optimizer):
    files = sorted((optimizer / 'src').glob('*.js'))
    files += [optimizer / 'scripts/geometry_glb.js', optimizer / 'scripts/lod_v2.js', optimizer / 'package-lock.json']
    digest = hashlib.sha256()
    for path in files:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prepare_product(s3, target, product, url, optimizer, tool_version, scratch, build=True):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', product):
        raise ValueError('invalid product ID')
    # A source is the render asset URL, or {'url': ..., 'dimensions': {'width', 'height', 'depth'} in mm} so the LOD
    # tool checks the model's units against the product size instead of guessing them from the extent.
    # 'modelingId': the upload worker makes the LODs right after an upload, before it knows any product (a modeling is
    # shared by the products that use it), under modelings/<modelingId>/LOD/. A bake then copies them to its product.
    expect_mm, modeling_id, editor_url = None, None, None
    if isinstance(url, dict):
        dims = url.get('dimensions') or {}
        expect_mm = [float(dims[k]) for k in ('width', 'height', 'depth') if float(dims.get(k) or 0) > 0] or None
        modeling_id = url.get('modelingId')
        if not (isinstance(modeling_id, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,128}', modeling_id)) \
                or modeling_id == product:
            modeling_id = None
        # 'source': the file to build from when the renderAsset itself cannot be read (an old product whose
        # renderAsset is a missing three.js JSON, its editorAsset the real one). The index stays under 'url'.
        build_from = url.get('source') or url['url']
        # 'editorAsset': the model the editor shows; its geometry levels are made from it (editor_geometry)
        editor_url = url.get('editorAsset') if isinstance(url.get('editorAsset'), str) else None
        url = url['url']
    else:
        build_from = url
    source, key = source_asset(build_from)
    revision = head(s3, source, key)
    if revision is None:
        raise FileNotFoundError('registered source is missing from S3')
    # Registered render folders are versioned. The source key and ETag invalidate the set on updates.
    # A three.js JSON source also depends on its converter (only then: no GLB / glTF LOD is made again for it).
    legacy = [legacy_tool_version()] if PurePosixPath(key).suffix.lower() == '.json' else []
    version = hashlib.sha256(json.dumps([source, key, revision['ETag'], revision.get('VersionId'),
                                        tool_version, LEVELS, MODES, CODEC, UV2_STEP] + legacy
                                       + ([HEAVY_LEVELS] if (by_shape := shape_reducible(s3, source, key, revision)) else [])
                                       ).encode()).hexdigest()
    # LOD0 has its own version (source + LOD0 tools), so a LOD1/LOD2 change reuses it: _make_levels then builds only
    # the other levels from the stored LOD0, which also keeps the lightmap UV2 they share.
    lod0 = hashlib.sha256(json.dumps([source, key, revision['ETag'], revision.get('VersionId'),
                                      lod0_tool_version(optimizer), UV2_STEP, 'LOD0'] + legacy).encode()).hexdigest()
    keys = {level: f'modelings/{product}/LOD/{level}/{lod0 if LEVELS[level] is None else version}.glb'
            for level in LEVELS}
    cached = {level: head(s3, target, name) for level, name in keys.items()}
    missing = [level for level, obj in cached.items() if obj is None]
    if missing and modeling_id:
        copied = adopt_modeling_levels(s3, target, product, modeling_id, keys, missing)
        for level in copied:
            cached[level] = head(s3, target, keys[level])
        missing = [level for level, obj in cached.items() if obj is None]
    # A model the LOD tool cannot take (geometry_glb.js v1: 'Requires indexed triangles ...') failed again on every bake:
    # prod Aupe1U1UQF 2026-12-11, 3 products, 330 s of the product LOD step for 0 new LODs. The failure is stored
    # for this exact source + tool version; a new upload or a tool change makes a new version and tries again.
    failed_key = f'modelings/{product}/LOD/failed/{version}.json'
    if missing and (known_failure(s3, target, failed_key) or
                    (modeling_id and known_failure(s3, target, f'modelings/{modeling_id}/LOD/failed/{version}.json'))):
        raise KnownFailure('LOD tool failed on this source before (cached)')
    if missing and not build:
        # --check-only (scene bake): never wait for a LOD here. The LOD server makes it (main() queues it).
        raise NotBuiltHere(f'missing {missing}: queued for the LOD server')
    if missing and cached['LOD0'] is None:
        # Seconds instead of minutes: read only the source's glTF JSON and ask the LOD tool's own input rules first.
        # A source it cannot take is stored as failed before any download, glTF pack or Blender UV2 run.
        reason = precheck_source(s3, source, key, revision)
        if reason:
            _store_failure(s3, target, failed_key, f'precheck: {reason}')
            raise KnownFailure(f'LOD tool cannot take this source ({reason})')
    reports = {}
    if missing:
        try:
            reports = _make_levels(s3, target, keys, cached, missing, source, key, revision, optimizer, scratch,
                                   version, expect_mm, by_shape)
        except (subprocess.CalledProcessError, ValueError) as exc:
            if not out_of_memory(exc):
                _store_failure(s3, target, failed_key, describe(exc))
            raise
    if editor_url and build:
        geometry, geometry_source = editor_geometry(s3, target, product, editor_url, optimizer, tool_version, scratch,
                                                    expect_mm), editor_url
    else:
        geometry, geometry_source = kept_editor_geometry(s3, target, product, url)
        if geometry_source is None:
            geometry = geometry_copies(s3, target, product, keys, version, optimizer, scratch)
    if build:
        count = heavy_render_copy(s3, target, url, build_from, source, key, revision, optimizer, scratch, expect_mm)
    else:
        count = stored_index(s3, target, product, url).get('triangles')
    write_index(s3, target, product, url, revision, version, keys, geometry, geometry_source, count)
    return {'version': version, 'reused': [level for level in LEVELS if level not in missing], 'levels': reports,
            'models': {level: f's3://{target}/{name}' for level, name in keys.items()}, 'geometry': geometry}


CDN_HOSTS = {bucket: host for host, bucket in SOURCE_HOSTS.items()}


def source_index_name(url):
    """by-source index file name of a renderAsset URL (the exact string the product API returns)."""
    return hashlib.sha256(url.encode('utf-8')).hexdigest()[:20] + '.json'
INDEX_SCHEMA = 1


def write_index(s3, target, product, url, revision, version, keys, geometry, geometry_source=None, count=None):
    """modelings/<product>/LOD/index.json: the current LOD set of this product (or modeling), for readers that cannot
    compute the version (editor, viewers): the source it was made from and the public URL of every level.
    A reader uses it only while 'source' equals the product's current renderAsset; LOD1 / LOD2 carry no textures and
    take LOD0's (pipeline/glb_attach_lod0.mjs rules). Best effort: a failure only leaves the previous index."""
    host = CDN_HOSTS.get(target)
    if not host:
        return
    base = f'https://{host}/'
    body = {'schema': INDEX_SCHEMA, 'version': version, 'source': url, 'sourceETag': revision.get('ETag'),
            'levels': {level: base + name for level, name in keys.items()},
            'geometry': {level: base + key.split(f's3://{target}/', 1)[1] for level, key in (geometry or {}).items()},
            'textures': {'LOD0': 'embedded', 'LOD1': 'LOD0', 'LOD2': 'LOD0', 'geometry': 'editorAsset'},
            'bindBy': ['materialIndex', 'materialName', 'primitiveIndex', 'firstMaterial']}
    if geometry_source:
        # 'geometry' was made from this editor model: a reader uses it only while its editorAsset is this URL, and
        # then binds by material name (the same names, the same order)
        body['geometrySource'] = geometry_source
        body['bindBy'] = ['materialName', 'materialIndex']
    if isinstance(count, int):
        # Triangles of the source. Its presence tells the queue writer (render-package-fast has_index) that the
        # reduced LOD0 of a heavy model was looked at.
        body['triangles'] = count
        if count >= HEAVY_TRIANGLES:
            body['heavyStep'] = HEAVY_FORCE
    # The CDN keeps JSON 3 days (max-age=259200), so a reader looks up the index of its renderAsset URL:
    # by-source/<first 20 hex of sha256(renderAsset URL)>.json. index.json is the latest, for people.
    data = json.dumps(body, indent=1).encode()
    try:
        for name in (f'by-source/{source_index_name(url)}', 'index.json'):
            s3.put_object(Bucket=target, Key=f'modelings/{product}/LOD/{name}', ContentType='application/json',
                          CacheControl='no-cache', Body=data)
    except ClientError as exc:
        print(f'Product LOD index not written: {product}: {exc}', flush=True)


def stored_index(s3, target, product, url):
    """The current index of this product and renderAsset, {} when there is none or it cannot be read."""
    try:
        response = s3.get_object(Bucket=target, Key=f'modelings/{product}/LOD/by-source/{source_index_name(url)}')
        with closing(response['Body']) as body:
            index = json.loads(body.read())
    except Exception:   # noqa: BLE001 - no index yet, or unreadable
        return {}
    return index if isinstance(index, dict) else {}


def kept_editor_geometry(s3, target, product, url):
    """(geometry, geometrySource) of the current index when it was made from an editor model, else ({}, None): the
    render levels' copies are used. A scene bake (no editorAsset in its sources) then keeps the editor levels the LOD
    server made."""
    host = CDN_HOSTS.get(target)
    index = stored_index(s3, target, product, url)
    source = index.get('geometrySource')
    if not (isinstance(source, str) and source and host):
        return {}, None
    prefix = f'https://{host}/'
    geometry = {level: f's3://{target}/{u[len(prefix):]}' for level, u in (index.get('geometry') or {}).items()
                if isinstance(u, str) and u.startswith(prefix)}
    return geometry, source


def triangle_count(doc):
    """Triangles of a glTF JSON, every mesh once."""
    total = 0
    for mesh in doc.get('meshes', []):
        for prim in mesh.get('primitives', []):
            if prim.get('mode', 4) == 4:
                accessor = prim['indices'] if prim.get('indices') is not None else prim['attributes']['POSITION']
                total += doc['accessors'][accessor]['count'] // 3
    return total


def source_triangles(s3, bucket, key, revision):
    """triangle_count of a stored GLB / glTF, None when it cannot be read (a three.js JSON too)."""
    if PurePosixPath(key).suffix.lower() not in {'.glb', '.gltf'}:
        return None
    try:
        return triangle_count(source_json(s3, bucket, key, revision))
    except Exception:   # noqa: BLE001 - only decides whether the model is heavy: unknown keeps the uploaded one
        return None


def heavy_command(optimizer, source, made, triangles, expect_mm, codec, error_mm=HEAVY_LOD0['error_mm']):
    """lod_v2.js for the reduced LOD0 of a heavy model."""
    cmd = ['node', str(optimizer / 'scripts/lod_v2.js'), str(source), str(made), f"--mode={HEAVY_LOD0['mode']}",
           f'--ratio={HEAVY_TARGET / triangles:.4f}', f'--error-mm={error_mm}',
           f"--normal-tol={HEAVY_LOD0['normal_tol']}", f"--normal-gain={HEAVY_LOD0['normal_gain']}", codec]
    if error_mm != HEAVY_LOD0['error_mm']:
        cmd += [f'--drop-small-mm={HEAVY_DROP_MM}', '--drop-small-rel=0.05']
    if expect_mm:
        cmd.append('--expect-mm=' + ','.join(str(v) for v in expect_mm))
    return cmd


def render_copy_key(url, etag):
    """S3 key of the reduced LOD0 the renderer loads instead of a registered renderAsset, or None. Computed from the
    URL and the source's ETag: render-package-fast common/util/blend_asset_source.py heavy_lod0_url() has the same
    rule. Never overwritten: the renderer names its own caches by the folder, so another source or HEAVY_STEP needs
    another folder. PRODUCT0 / RENDER0: the renderer treats the texture transforms of /product/ and /modelings/
    sources differently, by path."""
    parts = urlsplit(url).path.split('/')
    if (len(parts) not in (5, 6) or parts[1] not in ('modelings', 'product')
            or parts[3 if parts[1] == 'modelings' else -2].lower() != 'render'
            or PurePosixPath(parts[-1]).suffix.lower() not in {'.glb', '.gltf'}):
        return None
    kind = 'RENDER0' if parts[1] == 'modelings' else 'PRODUCT0'
    folder = hashlib.sha256('/'.join(parts).encode()).hexdigest()[:20]
    revision = hashlib.sha256(f'{etag.strip(chr(34))} {HEAVY_STEP}'.encode()).hexdigest()[:20]
    return unquote(f'modelings/{parts[2]}/LOD/{kind}/{folder}/{revision}/{PurePosixPath(parts[-1]).stem}.glb')


def heavy_input(source, prepared, optimizer, textured):
    """The model lod_v2.js reduces: every primitive indexed (it needs indices), and without the second UV when no
    texture reads it, because the borders of its islands may not be simplified (a UV2 of one island per face keeps
    every triangle). Images with the same bytes become one. textured=False: the editor model came without its textures; like its LOD1 / LOD2 it drops the
    UV2, and the editor keeps its own model when a material reads one. Returns the number of stacked copies removed."""
    subprocess.run(['node', '--input-type=module', '-e', '''
import {createIO} from './src/io.js';
import {weld, dedup} from '@gltf-transform/functions';
const io = await createIO();
const doc = await io.read(process.argv[1]);
const root = doc.getRoot();
// Byte-identical images are stored once. Materials stay: a material is changed by its name and place.
await doc.transform(dedup({propertyTypes: ['Texture']}));
// A textured material on a primitive without UV is invalid glTF and lod_v2.js refuses the whole file (2026-12-29,
// prod models of 564,000 and 580,000 triangles with a normal map). One UV for every vertex draws the same.
const maps = (m) => m && ['BaseColor', 'Normal', 'Occlusion', 'Emissive', 'MetallicRoughness'].some((n) => m[`get${n}Texture`]());
for (const mesh of root.listMeshes()) for (const p of mesh.listPrimitives()) {
  if (p.getAttribute('TEXCOORD_0') || !maps(p.getMaterial())) continue;
  p.setAttribute('TEXCOORD_0', doc.createAccessor().setType('VEC2').setBuffer(root.listBuffers()[0])
    .setArray(new Float32Array(2 * p.getAttribute('POSITION').getCount())));
}
if (root.listMeshes().some((m) => m.listPrimitives().some((p) => !p.getIndices()))) await doc.transform(weld());
const json = (await io.writeJSON(doc)).json;
const readsUv2 = (v) => v && typeof v === 'object' && (v.texCoord > 0 || Object.values(v).some(readsUv2));
if (process.argv[3] !== 'textured' || !readsUv2(json.materials ?? [])) {
  // Every UV after the first: a gap (TEXCOORD_2 without TEXCOORD_1) is invalid glTF and lod_v2.js refuses the file, so
  // the heavy model got no reduced LOD0 (dev 2026-12-28, an uploaded chair with three UV sets).
  for (const m of root.listMeshes()) for (const p of m.listPrimitives()) {
    for (const s of p.listSemantics()) if (/^TEXCOORD_[1-9]/.test(s)) p.setAttribute(s, null);
  }
}
await io.write(process.argv[2], doc);
''', str(source), str(prepared), 'textured' if textured else 'plain'], cwd=optimizer, check=True, capture_output=True)
    # 같은 면이 겹쳐 쌓인 모델은 겹 때문에 거의 줄지 않는다(2026-12-28 표본: 8,504 -> 7,434, 한 겹만 남기면 4,664).
    # LOD1 / LOD2 처럼 한 겹만 남긴다.
    single = prepared.with_name(f'{prepared.stem}.single.glb')
    unstacked = subprocess.run(['node', str(HERE / 'glb_unstack.mjs'), str(prepared), str(single)],
                               env={**os.environ, 'EB_LOD_TOOL': str(optimizer)}, check=True, capture_output=True)
    if not single.is_file():
        return 0
    os.replace(single, prepared)
    return json.loads(unstacked.stdout.strip().splitlines()[-1])['removed']


def reduce_heavy(source, made, triangles, optimizer, expect_mm, codec, textured, limit=HEAVY_TRIANGLES):
    """Write the reduced LOD0 of a heavy model to `made`; returns the report of the tool that made it ('forced' True
    for step 1).

    1. glb_force_lod0.mjs, only for a repeating texture whose UV has one island per triangle: joined, reduced by shape,
       UV laid again. It must come first: lod_v2.js removes almost nothing of such a model (prod 2026-12-28, a chair:
       249,978 -> 243,926), and where it does (the editor model of the same chair) it shrinks loose triangles and
       tears holes into the surface.
    2. Every other model: lod_v2.js within 1 mm, UV and normals kept, then with a larger error while it stays over
       `limit`. None gets it under the limit: the last result.
    3. Render copy only (limit under HEAVY_TRIANGLES): still larger errors, then glb_decimate.py. The caller must
       check how it draws."""
    prepared = made.with_name(f'{made.stem}.in.glb')
    removed = heavy_input(source, prepared, optimizer, textured)

    def run(cmd):
        subprocess.run(cmd, cwd=optimizer, env={**os.environ, 'EB_LOD_TOOL': str(optimizer)}, check=True,
                       capture_output=True)
        info = json.loads(made.with_suffix('.json').read_text())
        if removed:   # 올린 모델에 견준 값으로 적는다. 겹을 지운 것도 줄인 것이다
            info.update(before=triangles, share=info['after'] / triangles)
        return info

    by_shape = ['node', str(HERE / 'glb_force_lod0.mjs'), str(prepared), str(made), f'--target={HEAVY_TARGET}',
                f'--max={limit - 1}', f'--drop-mm={HEAVY_DROP_MM}']
    if expect_mm:
        by_shape.append('--expect-mm=' + ','.join(str(v) for v in expect_mm))
    if not textured:
        # The editor's copy may be rougher than the renderer's (user decision 2026-12-28): the chair 99,575 triangles
        # instead of 192,811, and half the download.
        by_shape += ['--by-material', '--errors-mm=2,3', '--crease=80']
    render = limit < HEAVY_TRIANGLES
    try:
        info = {**run(by_shape), 'forced': True}
        return decimate_heavy(made, info, triangles) if render and info['after'] >= limit else info
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 3:   # 3: not this kind of model. 4: loose triangles, nothing may reduce it
            raise
    for error_mm in (HEAVY_LOD0['error_mm'], *HEAVY_FORCE_MM, *(RENDER_HEAVY_FORCE_MM if render else ())):
        left = max(triangles - removed, HEAVY_TARGET)   # 겹을 지운 뒤의 수로 목표 비율을 잡는다
        try:
            info = run(heavy_command(optimizer, prepared, made, left, expect_mm, codec, error_mm))
        except subprocess.CalledProcessError as exc:
            if error_mm not in RENDER_HEAVY_FORCE_MM or out_of_memory(exc):
                raise
            break   # the last result stays
        if info['after'] < limit:
            return info
    return decimate_heavy(made, info, triangles) if render else info


def decimate_heavy(made, info, triangles):
    """glb_decimate.py over lod_v2.js's result. `info` unchanged, `made` untouched, when Blender cannot do better."""
    blender = os.environ.get('EB_BLENDER')
    if not blender:
        return info
    forced = made.with_name(f'{made.stem}.decimated.glb')
    try:
        out = subprocess.run([blender, '-b', '--factory-startup', '--python-exit-code', '1', '--python',
                              str(HERE / 'glb_decimate.py'), '--', str(made), str(forced), str(HEAVY_TARGET)],
                             check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        if out_of_memory(exc):
            raise
        print(f'Product LOD0 of a heavy model, decimate failed: {describe(exc)}', flush=True)
        return info
    after = next((int(line.split()[1]) for line in out.stdout.splitlines() if line.startswith(b'DECIMATED ')), None)
    if after is None or after >= info['after']:
        return info
    os.replace(forced, made)
    return {**info, 'after': after, 'share': after / triangles, 'forced': True}


def looks_like(source, made):
    """heavy_check.py: {'ok': the copy draws like the source, ...worst view}. Without Blender nothing is checked, so
    nothing passes."""
    blender = os.environ.get('EB_BLENDER')
    if not blender:
        return {'ok': False, 'why': 'EB_BLENDER is not set'}
    out = subprocess.run([blender, '-b', '--factory-startup', '--python-exit-code', '1', '--python',
                          str(HERE / 'heavy_check.py'), '--', str(source), str(made)], check=True, capture_output=True)
    line = next((line for line in out.stdout.splitlines() if line.startswith(b'CHECK ')), None)
    return json.loads(line[6:]) if line else {'ok': False, 'why': 'no result'}


def heavy_level(source, made, level, triangles, optimizer, expect_mm, textured):
    """Replace `made` (LOD1 / LOD2 of a heavy model that lod_v2.js could not reduce) by a level reduced by shape,
    and return its share of `triangles`. None, `made` untouched, when the model is not the tool's kind (exit 3 / 4:
    UV not broken per triangle, atlas, normal map, loose triangles)."""
    share, errors = HEAVY_LEVELS[level]
    prepared, shaped = (made.with_name(f'{made.stem}.{n}.glb') for n in ('in', 'shape'))
    heavy_input(source, prepared, optimizer, textured)   # also drops a UV2 no texture reads
    cmd = ['node', str(HERE / 'glb_force_lod0.mjs'), str(prepared), str(shaped), f'--target={int(triangles * share)}',
           f'--max={int(triangles * share * 1.02)}', f'--errors-mm={errors}', f"--drop-mm={LEVELS[level]['drop_mm']}",
           '--copies-only']
    if expect_mm:
        cmd.append('--expect-mm=' + ','.join(str(v) for v in expect_mm))
    if not textured:
        cmd += ['--by-material', '--crease=80']
    try:
        subprocess.run(cmd, cwd=optimizer, env={**os.environ, 'EB_LOD_TOOL': str(optimizer)}, check=True,
                       capture_output=True)
    except subprocess.CalledProcessError as exc:
        if exc.returncode not in (3, 4):
            raise
        return None
    info = json.loads(shaped.with_suffix('.json').read_text())
    shaped.replace(made)
    return info['after'] / triangles


def worth_storing(info, limit=HEAVY_TRIANGLES):
    """A reduced LOD0 that is clearly lighter, or that came under the limit."""
    return info['share'] <= EDITOR_KEEP_SHARE or info['after'] < limit


def heavy_render_copy(s3, target, url, build_from, source, key, revision, optimizer, scratch, expect_mm):
    """Store the reduced LOD0 of a heavy render model (textures embedded, names and material order kept, no meshopt:
    Blender reads it). Returns the source's triangle count, None when it should be tried again the next time the
    product is queued (S3 error). A model the tool cannot reduce counts as looked at; a tool killed for memory is
    raised, prepare_all then runs the product alone. Without a copy the renderer loads the uploaded model."""
    triangles = source_triangles(s3, source, key, revision)
    if triangles is None:
        return 0 if PurePosixPath(key).suffix.lower() == '.json' else None   # a three.js JSON is never heavy
    name = render_copy_key(url, revision['ETag'])
    if triangles < RENDER_HEAVY_TRIANGLES or name is None or build_from != url:
        return triangles
    try:
        if head(s3, target, name) is not None:
            return triangles
        with tempfile.TemporaryDirectory(prefix='product-lod-heavy-', dir=scratch) as tmp:
            work = Path(tmp).resolve()
            made = work / 'heavy0.glb'
            model = stage_source(s3, source, key, revision, work, optimizer)
            info = reduce_heavy(model, made, triangles, optimizer, expect_mm, '--codec=none', textured=True,
                                limit=RENDER_HEAVY_TRIANGLES)
            print(f"Product LOD0 of a heavy model: {info['before']} -> {info['after']} triangles "
                  f"({info['limit'] or 'target reached'})", flush=True)
            if worth_storing(info, RENDER_HEAVY_TRIANGLES):
                seen = looks_like(model, made)
                if seen['ok']:
                    put_once(s3, target, name, made, HEAVY_STEP)
                else:
                    print(f'Product LOD0 of a heavy model not stored, it draws differently: {name} {seen}',
                          flush=True)
        return triangles
    except Exception as exc:   # noqa: BLE001 - optional
        if out_of_memory(exc):
            raise
        print(f'Product LOD0 of a heavy model skipped: {describe(exc)}', flush=True)
        return triangles if isinstance(exc, (subprocess.CalledProcessError, ValueError)) else None


def strip_textures(doc):
    """The glTF JSON without images, textures and material extensions (they hold textures too): the geometry levels
    carry material names and values only, the editor keeps its own KTX2 textures."""
    for material in doc.get('materials', []):
        pbr = material.get('pbrMetallicRoughness') or {}
        for name in ('baseColorTexture', 'metallicRoughnessTexture'):
            pbr.pop(name, None)
        # Authoring metadata can contain a second copy of the image as a data URI.
        for name in ('normalTexture', 'occlusionTexture', 'emissiveTexture', 'extensions', 'extras'):
            material.pop(name, None)
    for name in ('images', 'textures', 'samplers'):
        doc.pop(name, None)
    for name in ('extensionsUsed', 'extensionsRequired'):
        if name in doc:
            doc[name] = [e for e in doc[name] if not e.startswith(('KHR_texture_', 'KHR_materials_', 'EXT_texture_'))]
            if not doc[name]:
                doc.pop(name)
    return doc


def stage_editor_model(s3, bucket, key, work):
    """The editor model as a local GLB / glTF without textures (a glTF's buffers next to it)."""
    if PurePosixPath(key).suffix.lower() == '.glb':
        path = work / 'editor.glb'
        s3.download_file(bucket, key, str(path))
        return path
    response = s3.get_object(Bucket=bucket, Key=key)
    with closing(response['Body']) as body:
        doc = strip_textures(json.loads(body.read()))
    folder = PurePosixPath(key).parent
    for buffer in doc.get('buffers', []):
        uri = buffer.get('uri')
        if not uri or uri.startswith('data:'):
            continue
        name = unquote(uri)
        if PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts:
            raise ValueError(f'editor model buffer outside its folder: {uri}')
        local = work / name
        local.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, str(folder / name), str(local))
    path = work / 'editor.gltf'
    path.write_text(json.dumps(doc))
    return path


def editor_geometry(s3, target, product, editor_url, optimizer, tool_version, scratch, expect_mm):
    """{level: s3 URL} of the geometry levels made from the editor model (EDITOR_GEO_STEP). Best effort: any
    failure returns what is stored, and the editor then draws its own model. Which levels were worth storing is kept
    in modelings/<product>/LOD/editor/<version>.json, so a model is decimated once per version."""
    try:
        bucket, key = source_asset(editor_url)
        if PurePosixPath(key).suffix.lower() not in {'.glb', '.gltf'}:
            return {}   # an old three.js JSON editor model: no editor levels
        revision = head(s3, bucket, key)
        if revision is None:
            return {}
        triangles = source_triangles(s3, bucket, key, revision) or 0
        heavy = triangles >= HEAVY_TRIANGLES   # only these get a new version: other models keep their stored levels
        version = hashlib.sha256(json.dumps([bucket, key, revision['ETag'], revision.get('VersionId'), tool_version,
                                             LEVELS, EDITOR_KEEP_SHARE, EDITOR_GEO_STEP]
                                            + ([HEAVY_LOD0, HEAVY_TARGET, HEAVY_STEP, HEAVY_FORCE] if heavy else [])
                                            + ([HEAVY_LEVELS] if (by_shape := shape_reducible(s3, bucket, key, revision)) else [])
                                            ).encode()).hexdigest()
        marker = f'modelings/{product}/LOD/editor/{version}.json'
        if head(s3, target, marker) is not None:
            response = s3.get_object(Bucket=target, Key=marker)
            with closing(response['Body']) as body:
                kept = json.loads(body.read()).get('levels') or {}
            return {level: f's3://{target}/{name}' for level, name in kept.items() if name}
        kept, complete = {}, True
        env = {**os.environ, 'EB_LOD_TOOL': str(optimizer)}
        with tempfile.TemporaryDirectory(prefix='product-lod-editor-', dir=scratch) as tmp:
            work = Path(tmp).resolve()
            model = stage_editor_model(s3, bucket, key, work)
            full = work / 'editor0.glb'   # float GLB for lod_v2.js (it reads GLB only)
            subprocess.run(['node', str(HERE / 'glb_geo_only.mjs'), str(model), str(full), '--no-quantize'],
                           env=env, check=True, capture_output=True)
            # A third UV set and up would leave a gap once lod_v2.js drops TEXCOORD_1 (glb_two_uvs.mjs, in place).
            subprocess.run(['node', str(HERE / 'glb_two_uvs.mjs'), str(full), str(full)], env=env, check=True,
                           capture_output=True)
            uploaded = full
            for level, spec in LEVELS.items():
                if spec is None and not heavy:
                    continue   # LOD0 is the editor model itself
                made, geo = work / f'{level.lower()}.glb', work / f'{level.lower()}.{EDITOR_GEO_STEP}.glb'
                if spec is None:
                    try:
                        info = reduce_heavy(full, made, triangles, optimizer, expect_mm, CODEC, textured=False)
                        worth = worth_storing(info)
                        if info.get('forced'):
                            full = made   # LOD1 / LOD2 of the uploaded triangles, each loose, would tear
                    except (subprocess.CalledProcessError, OSError, MemoryError) as exc:
                        # The editor then shows its own model up close; LOD1 / LOD2 must not be lost with it.
                        print(f'Product LOD editor LOD0 skipped: {product}: {describe(exc)}', flush=True)
                        complete = not out_of_memory(exc)
                        continue
                else:
                    cmd = ['node', str(optimizer / 'scripts/lod_v2.js'), str(full), str(made), '--mode=editor',
                           f"--ratio={spec['ratio']}", f"--error-mm={spec['error_mm']}",
                           f"--normal-tol={spec['normal_tol']}", f"--normal-gain={spec['normal_gain']}", CODEC]
                    if spec.get('drop_mm'):
                        cmd += [f"--drop-small-mm={spec['drop_mm']}", f"--drop-small-rel={spec['drop_rel']}"]
                    if expect_mm:
                        cmd.append('--expect-mm=' + ','.join(str(v) for v in expect_mm))
                    subprocess.run(cmd, cwd=optimizer, check=True, capture_output=True)
                    worth = json.loads(made.with_suffix('.json').read_text())['share'] <= EDITOR_KEEP_SHARE
                    if by_shape and not worth:
                        worth = heavy_level(uploaded, made, level, triangles, optimizer, expect_mm, textured=False) is not None
                if not worth:
                    kept[level] = None   # hardly lighter than the editor model: not worth a download
                    continue
                subprocess.run(['node', str(HERE / 'glb_geo_only.mjs'), str(made), str(geo)],
                               env=env, check=True, capture_output=True)
                name = f'modelings/{product}/LOD/{level}/{version}.{EDITOR_GEO_STEP}.glb'
                put_once(s3, target, name, geo, version)
                kept[level] = name
        if complete:
            s3.put_object(Bucket=target, Key=marker, ContentType='application/json',
                          Body=json.dumps({'source': editor_url, 'levels': kept}).encode())
        return {level: f's3://{target}/{name}' for level, name in kept.items() if name}
    except Exception as exc:   # noqa: BLE001 - optional: the render levels and the bake never depend on it
        detail = getattr(exc, 'stderr', None)
        detail = detail.decode(errors='replace').strip().splitlines()[:2] if detail else repr(exc)
        print(f'Product LOD editor geometry skipped: {product}: {detail}', flush=True)
        return {}


def adopt_modeling_levels(s3, target, product, modeling_id, keys, missing):
    """Copy levels (and their geometry copies) the upload made under modelings/<modelingId>/LOD/ to this product's
    keys: same source and version, so the same bytes. Returns the levels copied. Any S3 error: nothing copied, the
    caller makes the level itself as before."""
    copied = []
    for level in missing:
        name = keys[level]
        src = f'modelings/{modeling_id}/' + name.split('/', 2)[2]
        try:
            if head(s3, target, src) is None:
                continue
            s3.copy_object(Bucket=target, Key=name, CopySource={'Bucket': target, 'Key': src},
                           MetadataDirective='COPY')
            copied.append(level)
            geo_src, geo = f'{src[:-len(".glb")]}.{GEO_STEP}.glb', f'{name[:-len(".glb")]}.{GEO_STEP}.glb'
            if head(s3, target, geo_src) is not None and head(s3, target, geo) is None:
                s3.copy_object(Bucket=target, Key=geo, CopySource={'Bucket': target, 'Key': geo_src},
                               MetadataDirective='COPY')
        except ClientError as exc:
            print(f'Product LOD copy from modeling skipped: {product} {level}: {exc}', flush=True)
    if copied:
        print(f'Product LOD: {product} reused {copied} made at upload (modeling {modeling_id})', flush=True)
    return copied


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


class NotBuiltHere(ValueError):
    pass


QUEUE_PREFIX = 'projects/_bake-assets/lod-queue/'   # read by render-package-fast modeling/util/product_lod_worker.py


def queue_for_lod_server(s3, target, deployment, sources, chunk=20):
    """Job files for the LOD server (same format as render-package-fast product_lod_after_upload.put_job)."""
    import uuid
    items = list(sources.items())
    for first in range(0, len(items), chunk):
        key = f'{QUEUE_PREFIX}{int(time.time() * 1000):015d}-{uuid.uuid4().hex[:8]}.json'
        s3.put_object(Bucket=target, Key=key, ContentType='application/json',
                      Body=json.dumps({'sources': dict(items[first:first + chunk]), 'deployment': deployment}).encode())


def known_failure(s3, target, key):
    """A failure stored for this source and tool version, except the one of a model without any UV layer: older
    workers kept only the first four traceback lines of it, and product_uv2.py takes such a model now."""
    if head(s3, target, key) is None:
        return False
    try:
        with closing(s3.get_object(Bucket=target, Key=key)['Body']) as body:
            lines = json.load(body)['error'].splitlines()
    except (ClientError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return True
    return not (len(lines) == 4 and lines[0].startswith('Traceback ') and 'product_uv2.py", line 105, in <module>' in lines[1])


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
    """Why lod_v2.js would fail on this model, or ''. It reads the model with glTF-Transform, so accessors shared
    between primitives and non-float attributes are fine (they stopped the v1 tool, geometry_glb.js). Shape keys and
    skins cannot follow a mesh whose vertices are removed. It reads every primitive's indices: a model without
    TEXCOORD_1 is re-exported by Blender first (product_uv2.py), which writes indexed triangles; one that keeps its
    own UV2 must already have them."""
    prims = [prim for mesh in doc.get('meshes', []) for prim in mesh.get('primitives', [])]
    if any(prim.get('targets') for prim in prims):
        return 'shape keys'
    if doc.get('skins'):
        return 'skin'
    if uv2_by_blender:
        return ''
    if any(prim.get('indices') is None for prim in prims):
        return 'triangles without indices'
    if any((prim.get('mode', 4)) != 4 for prim in prims):
        return 'lines or points'
    return ''

def precheck_source(s3, bucket, key, revision):
    """'' when the LOD tool can take the source, else the reason. Never fails the product on its own: an unread
    JSON returns '' and the normal path decides."""
    if PurePosixPath(key).suffix.lower() == '.json':
        return ''   # three.js JSON: converted to indexed triangles first (three_legacy_glb.py)
    try:
        doc = source_json(s3, bucket, key, revision)
    except Exception:   # noqa: BLE001 - only a shortcut: an unread source takes the normal path
        return ''
    prims = [prim for mesh in doc.get('meshes', []) for prim in mesh.get('primitives', [])]
    if not prims:
        return ''
    uv2_by_blender = any('TEXCOORD_1' not in prim.get('attributes', {}) for prim in prims if prim.get('mode', 4) == 4)
    return tool_rejects(doc, uv2_by_blender)


def _make_levels(s3, target, keys, cached, missing, source, key, revision, optimizer, scratch, version, expect_mm,
                 by_shape=False):
    """Build and store the missing levels (LOD0 from the source, the others from LOD0 with lod_v2.js). Returns
    {level: share / limit / units} of the levels made here."""
    reports = {}
    with tempfile.TemporaryDirectory(prefix='product-lod-', dir=scratch) as tmp:
        work = Path(tmp).resolve()
        if cached['LOD0'] is not None:
            # Reuse the stored LOD0 so LOD1/LOD2 share its generated UV2.
            lod0 = work / 'lod0.glb'
            s3.download_file(target, keys['LOD0'], str(lod0))
        else:
            lod0 = ensure_uv2(stage_source(s3, source, key, revision, work, optimizer), work, optimizer)
        expected = uv2_report(lod0, optimizer)['primitives']
        def level_path(level):
            return lod0 if LEVELS[level] is None else work / f'{level.lower()}.glb'
        # 같은 면이 겹쳐 쌓인 모델은 겹마다 다르게 줄어 조각 그늘이 생긴다: LOD1 / LOD2 는 한 겹만 남긴 사본에서 만든다
        # (glb_unstack.mjs). LOD0 는 올린 그대로 둔다. 겹친 면이 없으면 LOD0 를 그대로 쓴다.
        single = work / 'lod0.single.glb'
        if any(LEVELS[level] is not None for level in missing):
            subprocess.run(['node', str(HERE / 'glb_unstack.mjs'), str(lod0), str(single)],
                           env={**os.environ, 'EB_LOD_TOOL': str(optimizer)}, check=True, capture_output=True)
        base = single if single.is_file() else lod0
        # A primitive that was wholly a second layer is gone from `base`: LOD1 / LOD2 are checked against `base`.
        reduced = uv2_report(base, optimizer)['primitives'] if base != lod0 else expected
        for level in missing:
            spec = LEVELS[level]
            if spec is None:
                continue
            cmd = ['node', str(optimizer / 'scripts/lod_v2.js'), str(base), str(level_path(level)),
                   f"--mode={spec['mode']}", f"--ratio={spec['ratio']}", f"--error-mm={spec['error_mm']}",
                   f"--normal-tol={spec['normal_tol']}", f"--normal-gain={spec['normal_gain']}", CODEC]
            if spec.get('drop_mm'):
                cmd += [f"--drop-small-mm={spec['drop_mm']}", f"--drop-small-rel={spec['drop_rel']}"]
            if expect_mm:
                cmd.append('--expect-mm=' + ','.join(str(v) for v in expect_mm))
            subprocess.run(cmd, cwd=optimizer, check=True, capture_output=True)
            info = json.loads(level_path(level).with_suffix('.json').read_text())
            if by_shape and info['share'] > EDITOR_KEEP_SHARE:
                share = heavy_level(base, level_path(level), level, info['before'], optimizer, expect_mm, textured=True)
                if share is not None:
                    # A UV2 of its own: LOD0's is one island per triangle here, no level can keep it and get lighter.
                    (folder := work / f'{level}-uv2').mkdir()   # not `work`: LOD0 may be its uv2-out.glb
                    ensure_uv2(level_path(level), folder, optimizer).replace(level_path(level))
                    info = {**info, 'share': round(share, 4), 'limit': None, 'dropped': {}}
            # Stored without textures: they are LOD0's, under the same material names (2026-12-11: a 30 MB sofa
            # stored its textures three times). Geometry and the lightmap UV2 stay full precision.
            textured = level_path(level).with_name(f'{level.lower()}.textured.glb')
            level_path(level).replace(textured)
            subprocess.run(['node', str(HERE / 'glb_geo_only.mjs'), str(textured), str(level_path(level)), '--no-quantize'],
                           env={**os.environ, 'EB_LOD_TOOL': str(optimizer)}, check=True, capture_output=True)
            # Short of the target, the reason stays in the result: 'error' = the shape / shading / UV budget is
            # used up, 'topology' = protected UV2 borders, locked material borders or separate parts stop it.
            reports[level] = {'share': info['share'], 'limit': info['limit'], 'units': info['units']['unit'],
                              'unit_source': info['units']['source']}
            if info.get('dropped', {}).get('parts'):
                reports[level]['dropped'] = {k: info['dropped'][k] for k in ('parts', 'triangles', 'limitMm')}
        for level in missing:
            # Never publish a bake level without the lightmap UV channel (editor levels do not use it).
            if LEVELS[level] is None or LEVELS[level]['mode'] == 'bake':
                check_lod_uv2(level_path(level), level, expected if LEVELS[level] is None else reduced, optimizer)
        for level in missing:
            put_once(s3, target, keys[level], level_path(level), version)
    return reports

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('environment', choices=BUCKETS)
    parser.add_argument('sources', type=Path, help='JSON mapping product ID to registered render asset URL')
    parser.add_argument('report', type=Path)
    parser.add_argument('--allow-prod-write', action='store_true')
    parser.add_argument('--check-only', action='store_true',
                        help='reuse existing LODs only; queue the missing ones for the LOD server instead of making them')
    args = parser.parse_args()
    if args.environment == 'prod' and not args.allow_prod_write:
        parser.error('production writes require --allow-prod-write')

    sources = json.loads(args.sources.read_text(encoding='utf-8'))
    optimizer = Path(os.environ.get('EB_LOD_TOOL', Path.home() / '.local/webopt/glb-lod-optimizer')).resolve()
    tool_version = optimizer_version(optimizer)
    s3 = boto3.client('s3')   # low-level clients are thread safe

    def prepare(product, url):
        return prepare_product(s3, BUCKETS[args.environment], product, url, optimizer, tool_version, args.report.parent,
                               build=not args.check_only)

    workers = lod_workers()
    started = time.monotonic()
    total = len(sources)
    report('lod', total=total, completed=0)
    results = prepare_all(sources, prepare, workers, on_progress=lambda completed: report('lod', completed=completed))
    if args.check_only:
        queued = {p: sources[p] for p, item in results.items() if 'queued for the LOD server' in item.get('error', '')}
        if queued:
            try:
                queue_for_lod_server(s3, BUCKETS[args.environment], args.environment, queued)
                print(f'Product LOD: {len(queued)} missing, queued for the LOD server', flush=True)
            except ClientError as exc:
                print(f'Product LOD: missing ones not queued: {exc}', flush=True)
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
        lines = (exc.stderr or b'').decode(errors='replace').strip().splitlines()
        # A Python traceback says what went wrong on its last lines.
        lines = lines[-4:] if lines and lines[0].startswith('Traceback ') else lines[:4]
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
