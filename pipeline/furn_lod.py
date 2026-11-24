"""LOD0 / LOD1 / LOD2 of the baked furniture GLB that all use LOD0's UVs and lightmap.

LOD0 = furniture_high.glb cut into CHUNK-metre cells: every (mesh, cell) becomes its own node
<mesh name>__c<x>_<y>_<z> (cell = floor(triangle centre / CHUNK), world metres). The viewer switches
the LOD per cell; the cells used to be cut in the viewer for each LOD separately, so after
simplification a triangle could land in the next cell, and two neighbouring cells on different
LOD levels left holes (floor / buried layers showed through as black patches, 2026-11-19).
Cutting once here makes the cut edges open borders, which the simplifier keeps (LockBorder):
all three LODs of a cell end on the same edges.
LOD1 / LOD2 only remove vertices (glb-lod-optimizer geometry_glb.js): kept vertices keep their
position, TEXCOORD_0 and TEXCOORD_1. LOD1 and LOD2 (--lightmap-lock) also lock lightmap-island border
vertices, so no face spans two islands. LOD2 used --permissive (island borders freed, -36 % size) until
2026-11-22: its faces crossed the gutter between islands and read black from LOD0's lightmap. That showed
as black shards on sofas, pillows and blankets when zoomed out and on phones (dev bake 0a355151: dark
pixels 17 vs 2 at the overview, LOD0 1), so LOD2 now only takes a larger error than LOD1.
Each level aims at half the triangles of the level before it (EB_LOD_RATIO, 0.5): LOD1 = LOD0 / 2 built from
LOD0, LOD2 = LOD1 / 2 built from LOD1. The error is only the upper limit of a level (EB_LOD1_ERROR 5 mm,
EB_LOD2_ERROR 20 mm); a cell whose shape cannot lose half within it keeps more (2026-11-24: an error-only
LOD1 at 0.5 mm kept 99.8 % of an office's LOD0, so it was never delivered).
Run: python3 furn_lod.py <web_dir>
Env: EB_LOD_TOOL, EB_LOD1_ERROR (0.005 m), EB_LOD2_ERROR (0.02 m), EB_LOD_RATIO (0.5), EB_LOD_ABSOLUTE (1),
     EB_LOD_CHUNK_M (2.5)
Writes <web>/furniture_lod0.glb, furniture_lod1.glb, furniture_lod2.glb, furniture_lods.json. A level that keeps over
MIN_SHARE of LOD0's triangles is not written: its slot names LOD0 ('same_as').
"""
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

WEB = Path(sys.argv[1]).resolve()                  # absolute: the LOD tool runs in its own folder
TOOL = Path(os.environ.get('EB_LOD_TOOL', str(Path.home() / '.local/webopt/glb-lod-optimizer')))
ERRORS = {'lod1': float(os.environ.get('EB_LOD1_ERROR', '0.005')),
          'lod2': float(os.environ.get('EB_LOD2_ERROR', '0.02'))}
RATIO = float(os.environ.get('EB_LOD_RATIO', '0.5'))          # triangles of a level / the level it is built from
SOURCE = {'lod1': 'lod0', 'lod2': 'lod1'}
# Seam mode per level (see the docstring): both keep the lightmap-island borders.
MODES = {'lod1': '--lightmap-lock', 'lod2': '--lightmap-lock'}
# EB_LOD_ABSOLUTE=1 (default): the errors are metres in the scene. One primitive spans a whole flat
# (material x lightmap tile), so a share of its extent (=0) allowed ~10 cm at 0.01 and the inner
# layer of thin cloth (1-9 mm below the outer one) came through as black patches on rugs / blankets.
ABSOLUTE = os.environ.get('EB_LOD_ABSOLUTE', '1') == '1'
CHUNK = float(os.environ.get('EB_LOD_CHUNK_M', '2.5'))          # = CHUNK in web/index.html
# A level that keeps more than this share of LOD0's triangles is not delivered (its slot uses LOD0).
MIN_SHARE = 0.9
# Switch by the object's on-screen height (share of the viewport height); 10 % margin when coming closer.
RULES = {'web': {'lod1_below': 0.30, 'lod2_below': 0.10},
         'mobile': {'lod1_below': 0.40, 'lod2_below': 0.15}, 'hysteresis': 0.10}
DTYPE = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def read_glb(path):
    b = path.read_bytes()
    magic, _, _ = struct.unpack_from('<III', b, 0)
    if magic != 0x46546C67:
        raise SystemExit(f'not a GLB: {path}')
    jl = struct.unpack_from('<I', b, 12)[0]
    j = json.loads(b[20:20 + jl])
    bl = struct.unpack_from('<I', b, 20 + jl)[0]
    return j, memoryview(b)[28 + jl:28 + jl + bl]


def write_glb(path, j, bin_):
    while len(bin_) % 4:
        bin_.append(0)
    j['buffers'] = [{'byteLength': len(bin_)}]
    js = json.dumps(j, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, total))
        f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack('<II', len(bin_), 0x004E4942)); f.write(bin_)


def accessor(j, bin_, i):
    a = j['accessors'][i]
    bv = j['bufferViews'][a['bufferView']]
    n, dt = WIDTH[a['type']], np.dtype(DTYPE[a['componentType']])
    if bv.get('byteStride', n * dt.itemsize) != n * dt.itemsize or a.get('sparse'):
        raise SystemExit('furn_lod: interleaved or sparse accessors are not supported')
    off = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    return np.frombuffer(bin_, dt, a['count'] * n, off).reshape(a['count'], n), a


def cut_cells(j, bin_):
    """Copy of the GLB with every mesh cut into CHUNK cells, one node + mesh per cell
    (a mesh inside one cell keeps its node name). Vertices and their attributes are copied as is."""
    if any(k in j for k in ('animations', 'skins', 'images', 'materials', 'textures')):
        raise SystemExit('furn_lod: expects the geometry-only furniture GLB of furn_web.py')
    out = {'asset': j['asset'], 'scene': 0, 'scenes': [{'name': 'Scene', 'nodes': []}],
           'nodes': [], 'meshes': [], 'accessors': [], 'bufferViews': []}
    data = bytearray()

    def put(arr, src, target, minmax=False):
        while len(data) % 4:
            data.append(0)
        raw = np.ascontiguousarray(arr).tobytes()
        out['bufferViews'].append({'buffer': 0, 'byteOffset': len(data), 'byteLength': len(raw), 'target': target})
        data.extend(raw)
        a = {'bufferView': len(out['bufferViews']) - 1, 'componentType': src['componentType'],
             'count': len(arr), 'type': src['type']}
        if src.get('normalized'):
            a['normalized'] = True
        if minmax:
            a['min'], a['max'] = arr.min(0).tolist(), arr.max(0).tolist()
        out['accessors'].append(a)
        return len(out['accessors']) - 1

    scene_nodes = j['scenes'][j.get('scene', 0)]['nodes']
    cells = 0
    for ni in scene_nodes:
        node = j['nodes'][ni]
        if set(node) - {'mesh', 'name', 'scale', 'translation'}:
            raise SystemExit(f'furn_lod: node {node.get("name")} has a rotation / matrix / children')
        mesh = j['meshes'][node['mesh']]
        if len(mesh['primitives']) != 1:
            raise SystemExit(f'furn_lod: mesh {mesh.get("name")} has several primitives')
        p = mesh['primitives'][0]
        idx, ia = accessor(j, bin_, p['indices'])
        tri = idx.reshape(-1, 3).astype(np.int64)
        attrs = {k: accessor(j, bin_, v) for k, v in p['attributes'].items()}
        pos = attrs['POSITION'][0].astype(np.float64)
        s = np.asarray(node.get('scale', (1, 1, 1)), np.float64)
        t = np.asarray(node.get('translation', (0, 0, 0)), np.float64)
        key = np.floor((pos[tri].sum(1) / 3 * s + t) / CHUNK).astype(np.int64)
        ukeys, gid = np.unique(key, axis=0, return_inverse=True)
        gid = gid.ravel()
        order = np.argsort(gid, kind='stable')                 # triangle order kept inside a cell
        bounds = np.searchsorted(gid[order], np.arange(len(ukeys) + 1))
        for g, k in enumerate(ukeys.tolist()):
            sub = tri[order[bounds[g]:bounds[g + 1]]]
            used, inv = np.unique(sub, return_inverse=True)
            new = inv.reshape(-1, 3)
            itype = np.uint16 if len(used) <= 65535 else np.uint32
            prim = {k2: v for k2, v in p.items() if k2 not in ('attributes', 'indices')}
            prim['attributes'] = {name: put(arr[used], a, 34962, minmax=name == 'POSITION') for name, (arr, a) in attrs.items()}
            prim['indices'] = put(new.astype(itype).ravel(), {'componentType': 5123 if itype is np.uint16 else 5125,
                                                               'type': 'SCALAR'}, 34963)
            name = node['name'] if len(ukeys) == 1 else f'{node["name"]}__c{k[0]}_{k[1]}_{k[2]}'
            out['meshes'].append({'name': name, 'primitives': [prim]})
            out['nodes'].append({**{f: node[f] for f in ('scale', 'translation') if f in node},
                                 'name': name, 'mesh': len(out['meshes']) - 1})
            out['scenes'][0]['nodes'].append(len(out['nodes']) - 1)
            cells += 1
    return out, data, cells


def summary(path):
    j, _ = read_glb(path)
    prims = [p for m in j['meshes'] for p in m['primitives']]
    return {'nodes': sorted(n.get('name', '') for n in j['nodes'] if 'mesh' in n),
            'uv': sorted({k for p in prims for k in p['attributes'] if k.startswith('TEXCOORD_')}),
            'triangles': sum(j['accessors'][p['indices']]['count'] // 3 for p in prims),
            'bytes': path.stat().st_size}


t0 = time.perf_counter()
src = WEB / 'furniture_high.glb'
# what the LODs are built from: web_opt.py reuses furniture_lods.json only when this matches
SETTINGS = {'version': 6, 'errors': ERRORS, 'ratio': RATIO, 'source_level': SOURCE, 'modes': MODES, 'absolute': ABSOLUTE, 'chunk_m': CHUNK,
            'min_share': MIN_SHARE, 'source': [src.stat().st_size, src.stat().st_mtime_ns]}
if '--print-settings' in sys.argv:
    print(json.dumps(SETTINGS))
    raise SystemExit(0)
script = TOOL / 'scripts/geometry_glb.js'
if not script.exists():
    raise SystemExit(f'LOD tool missing: {script} (set EB_LOD_TOOL to a glb-lod-optimizer checkout with npm ci)')
j, bin_ = read_glb(src)
scales = {tuple(n.get('scale', (1, 1, 1))) for n in j['nodes'] if 'mesh' in n}
if ABSOLUTE and (len(scales) != 1 or len(set(next(iter(scales)))) != 1):
    raise SystemExit(f'EB_LOD_ABSOLUTE needs one uniform node scale, found {scales}')
unit = next(iter(scales))[0] if ABSOLUTE else 1.0                 # metres per mesh unit
cut, data, n_cells = cut_cells(j, bin_)
del j, bin_
lod0 = WEB / 'furniture_lod0.glb'
write_glb(lod0, cut, data)
del cut, data
base = summary(lod0)
for lod in ERRORS:   # files of an earlier run must not stand in for a level this run skips
    (WEB / f'furniture_{lod}.glb').unlink(missing_ok=True)
    (WEB / f'furniture_{lod}.opt.glb').unlink(missing_ok=True)
with tempfile.TemporaryDirectory(dir=WEB) as tmp:
    stem = Path(tmp) / 'lod'
    tool_err = {lod: round(e / unit, 6) for lod, e in ERRORS.items()}
    built = {'lod0': lod0}
    for lod in ('lod1', 'lod2'):
        # from the level before it; when that one was not worth delivering, from LOD0 with the combined ratio
        src_lod = SOURCE[lod] if SOURCE[lod] in built else 'lod0'
        ratio = RATIO if src_lod == SOURCE[lod] else RATIO ** 2
        r = subprocess.run(['node', str(script), str(built[src_lod]), str(stem), str(tool_err[lod]),
                            '--codec=none', MODES[lod], f'--target-ratio={ratio}',
                            *(['--absolute-error'] if ABSOLUTE else [])],
                           capture_output=True, text=True, cwd=TOOL)
        if r.returncode:
            raise SystemExit(f'geometry_glb.js failed ({lod})\n' + r.stderr[-1500:])
        os.replace(stem.with_name(f'lod.{round(tool_err[lod] * 1e6)}ppm.glb'), WEB / f'furniture_{lod}.glb')
        stem.with_name('lod.json').unlink(missing_ok=True)   # the tool will not overwrite its report
        if summary(WEB / f'furniture_{lod}.glb')['triangles'] <= MIN_SHARE * base['triangles']:
            built[lod] = WEB / f'furniture_{lod}.glb'

if base['triangles'] != summary(src)['triangles']:
    raise SystemExit('lod0: the cell cut changed the triangle count')
info = {'lod0': {'model': lod0.name, 'source': src.name, 'cells': n_cells, 'chunk_m': CHUNK,
                 **{k: base[k] for k in ('triangles', 'bytes')}}}
for lod in ERRORS:
    path = WEB / f'furniture_{lod}.glb'
    s = summary(path) if path.exists() else None
    if s is None or s['triangles'] > MIN_SHARE * base['triangles']:
        # not worth a download: the slot points to LOD0 (web_opt.py / the viewer reuse that file)
        path.unlink(missing_ok=True)
        info[lod] = {'model': lod0.name, 'same_as': 'lod0', 'triangles': base['triangles'],
                     'share': round(s['triangles'] / base['triangles'], 3) if s else None}
        continue
    # same cells and UV channels as LOD0, otherwise the LOD0 lightmap cannot be reused
    if s['nodes'] != base['nodes'] or s['uv'] != base['uv']:
        raise SystemExit(f'{lod}: node names or UV channels differ from LOD0')
    if s['triangles'] > base['triangles']:
        raise SystemExit(f'{lod}: more triangles than LOD0')
    info[lod] = {'model': f'furniture_{lod}.glb', 'max_error_m' if ABSOLUTE else 'max_error': ERRORS[lod],
                 'target_ratio': RATIO,
                 'mode': MODES[lod].lstrip('-'),
                 'triangles': s['triangles'], 'bytes': s['bytes'], 'share': round(s['triangles'] / base['triangles'], 3)}
info.update(rules=RULES, lightmap='all LODs use the LOD0 lightmap on TEXCOORD_1', settings=SETTINGS)
(WEB / 'furniture_lods.json').write_text(json.dumps(info, indent=1))
print('FURN_LOD', json.dumps({k: {kk: v.get(kk) for kk in ('triangles', 'share', 'cells')} for k, v in info.items() if k.startswith('lod')}),
      round(time.perf_counter() - t0, 1), 's', flush=True)
