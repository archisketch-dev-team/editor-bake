"""LOD0 / LOD1 / LOD2 of the baked furniture GLB that all use LOD0's UVs and lightmap.

LOD0 = furniture_high.glb cut into CHUNK-metre cells: every (mesh, cell) becomes its own node
<mesh name>__c<x>_<y>_<z> (cell = floor(triangle centre / CHUNK), world metres). The viewer switches
the LOD per cell; the cells used to be cut in the viewer for each LOD separately, so after
simplification a triangle could land in the next cell, and two neighbouring cells on different
LOD levels left holes (floor / buried layers showed through as black patches, 2026-11-19).
Cutting once here makes the cut edges open borders, which the simplifier keeps (LockBorder):
all three LODs of a cell end on the same edges.
LOD1 / LOD2 only remove vertices (glb-lod-optimizer geometry_glb.js): kept vertices keep their
position, TEXCOORD_0 and TEXCOORD_1. LOD1 and LOD2 (--uv-lock) also lock the border vertices of every UV
island (texture and lightmap), so no face spans two islands. LOD2 used --permissive (island borders freed, -36 % size) until
2026-11-22: its faces crossed the gutter between islands and read black from LOD0's lightmap. That showed
as black shards on sofas, pillows and blankets when zoomed out and on phones (dev bake 0a355151: dark
pixels 17 vs 2 at the overview, LOD0 1), so LOD2 now only takes a larger error than LOD1.
Each level targets a fixed share of LOD0: LOD1 = LOD0 x EB_LOD_RATIO (0.5), LOD2 = LOD0 x EB_LOD2_RATIO (0.125).
LOD2 is then merged for far views (furn_far.py, EB_LOD2_MERGE=1): one mesh per lightmap tile and super cell.
LOD2 starts from the LOD1 candidate even when that candidate is too large to deliver to the viewer.
The error is the upper limit of a level (EB_LOD1_ERROR 5 mm,
EB_LOD2_ERROR 20 mm); a cell whose shape cannot lose half within it keeps more (2026-11-24: an error-only
LOD1 at 0.5 mm kept 99.8 % of an office's LOD0, so it was never delivered).
Run: python3 furn_lod.py <web_dir>
Env: EB_LOD_TOOL, EB_LOD1_ERROR (0.002 m), EB_LOD2_ERROR (0.006 m), EB_LOD1_MODE / EB_LOD2_MODE (--uv-lock), EB_LOD2_DROP_PART_M (0), EB_LOD_RATIO (0.5), EB_LOD_ABSOLUTE (1),
     EB_LOD_CHUNK_M (2.5)
Writes <web>/furniture_lod0.glb, furniture_lod1.glb, furniture_lod2.glb, furniture_lods.json. A level that keeps over
MIN_SHARE of LOD0's triangles is not written: its slot names LOD0 ('same_as').
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

WEB = Path(sys.argv[1]).resolve()                  # absolute: the LOD tool runs in its own folder
TOOL = Path(os.environ.get('EB_LOD_TOOL', str(Path.home() / '.local/webopt/glb-lod-optimizer')))
# Shape first (2026-11-26, user: LOD must not break the form): small errors, island borders locked on both levels and
# no part dropped, so a level only removes vertices the eye cannot miss. The bedside table (1,748 faces, glass top on a
# turned wood body) lost its form at 20 mm permissive + 5 cm part drop. A level that cannot lose 10 % within its error
# is simply not delivered (MIN_SHARE), so a low-poly product stays LOD0 at every distance.
ERRORS = {'lod1': float(os.environ.get('EB_LOD1_ERROR', '0.002')),
          'lod2': float(os.environ.get('EB_LOD2_ERROR', '0.006'))}
RATIO = float(os.environ.get('EB_LOD_RATIO', '0.5'))          # triangles of a level / the level it is built from
SOURCE = {'lod1': 'lod0', 'lod2': 'lod1'}
# Seam mode per level (see the docstring). LOD1 keeps the lightmap-island borders (seen fairly close, must not
# read black). LOD2 frees them (EB_LOD2_MODE, default --permissive): with lightmap-lock the 19 M-face office kept
# 88 % of LOD0 at LOD2 (2026-11-24, 27 M locked vertices), so far views were as heavy as close ones. Its faces may
# now cross an island gap, which reads the filled gap (combined_post.py fill, EB_FURN_LM_ZERO=classify) instead of
# the black buried texels of 2026-11-22; a little darkening is accepted at this distance.
# --uv-lock (2026-12-04, user: keep the UVs and the form, quality over triangle count): the borders of every UV set
# are locked, texture islands as well as lightmap islands. --lightmap-lock let texture-UV seams move, so a face could
# span two texture islands (stretched / swapped wood grain and fabric). Normal-only splits stay free, held by
# NORMAL_WEIGHT, so flat-shaded products still lose faces.
MODES = {'lod1': os.environ.get('EB_LOD1_MODE', '--uv-lock'), 'lod2': os.environ.get('EB_LOD2_MODE', '--uv-lock')}
# Normal weight of the simplifier's error, the same as LOD0's keep rule (glb-lod-optimizer REDUCE_KEEP_NORMAL_WEIGHT).
# 0.01 under --lightmap-lock spread bevel normals over big flat triangles (residential: area > 25 deg off its faces
# LOD1 2.03 -> 1.08 % at 0.25, 2026-12-04); 0.5 is the tool's default for locked seams.
NORMAL_WEIGHT = '--normal-weight=' + os.environ.get('REDUCE_KEEP_NORMAL_WEIGHT', '0.5')
# LOD2 triangle target as a share of LOD0 (EB_LOD2_RATIO), LOD1 stays LOD0 x EB_LOD_RATIO.
LOD2_RATIO = float(os.environ.get('EB_LOD2_RATIO', '0.125'))
# EB_LOD2_MERGE=1 (default): LOD2 is merged into few draw calls (furn_far.py); super cell = EB_LOD2_SUPER_CELLS^3 cells.
MERGE = os.environ.get('EB_LOD2_MERGE', '1') == '1'
SUPER = int(os.environ.get('EB_LOD2_SUPER_CELLS', '2'))
DROP_PART_M = float(os.environ.get('EB_LOD2_DROP_PART_M', '0'))      # furn_far.py: loose parts left out of LOD2 (0 = keep all)
# Instanced products' LOD2 error (furn_inst.py). Blender MCP check on a dining chair (2026-11-25): 5 cm kept 269 of 2,178
# triangles but bent the backrest (85 % of the LOD0 silhouette); 1 cm keeps 422 with 99 % of it, no black texels in either.
INST_LOD2_ERROR = float(os.environ.get('EB_INST_LOD2_ERROR', '0.006'))
# Instanced products seen small (under ~60 px, web/index.html INST_FAR_PX) get a coarse 'far' level (lod3): the office's
# 636 chairs and desks drew 15.9 M triangles at the overview because LOD1 / LOD2 kept 88 % / 55 % (2026-11-26, 23 fps).
# The shape-first LOD1 / LOD2 stay for anything seen larger, so the coarse form never shows up close.
INST_FAR_ERROR = float(os.environ.get('EB_INST_FAR_ERROR', '0.03'))
INST_FAR_RATIO = float(os.environ.get('EB_INST_FAR_RATIO', '0.08'))
INST_FAR_DROP_M = float(os.environ.get('EB_INST_FAR_DROP_M', '0.03'))
# Topology is free at this level (meshoptimizer simplifySloppy): a face may read a little of the lightmap gutter or join
# two parts, which does not show under 60 px.
INST_FAR_MODE = 'sloppy'   # pipeline/sloppy.mjs: the regular tool locks open borders, so chairs kept 64-82 % at 3 cm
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
SETTINGS = {'version': 10, 'errors': ERRORS, 'ratio': RATIO, 'lod2_ratio': LOD2_RATIO, 'merge': MERGE, 'super_cells': SUPER, 'drop_part_m': DROP_PART_M, 'inst_lod2_error': INST_LOD2_ERROR, 'inst_far': [INST_FAR_ERROR, INST_FAR_RATIO, INST_FAR_DROP_M, INST_FAR_MODE], 'source_level': SOURCE, 'modes': MODES, 'normal_weight': NORMAL_WEIGHT, 'absolute': ABSOLUTE, 'chunk_m': CHUNK,
            'min_share': MIN_SHARE, 'source': [src.stat().st_size, src.stat().st_mtime_ns],
            # web_opt.py reuses the LODs while these settings match: a furn_far.py change must rebuild LOD2
            'far_code': __import__('hashlib').sha1(Path(__file__).with_name('furn_far.py').read_bytes()).hexdigest()[:12],
            'inst_source': [(WEB / 'furniture_inst.glb').stat().st_size, (WEB / 'furniture_inst.glb').stat().st_mtime_ns]
            if (WEB / 'furniture_inst.glb').exists() else None}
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
    targets = {}
    constraints = {}
    for level, lod in enumerate(('lod1', 'lod2'), start=1):
        src_lod = SOURCE[lod]
        input_triangles = base['triangles'] if level == 1 else summary(built[src_lod])['triangles']
        target = max(1, int(base['triangles'] * (RATIO if level == 1 else LOD2_RATIO)))
        ratio = min(1.0, target / input_triangles)
        r = subprocess.run(['node', str(script), str(built[src_lod]), str(stem), str(tool_err[lod]),
                            '--codec=none', MODES[lod], NORMAL_WEIGHT, f'--target-ratio={ratio}',
                            *(['--absolute-error'] if ABSOLUTE else [])],
                           capture_output=True, text=True, cwd=TOOL)
        if r.returncode:
            raise SystemExit(f'geometry_glb.js failed ({lod})\n' + r.stderr[-1500:])
        output = WEB / f'furniture_{lod}.glb'
        os.replace(stem.with_name(f'lod.{round(tool_err[lod] * 1e6)}ppm.glb'), output)
        report = stem.with_name('lod.json')
        rows = json.loads(report.read_text())['variants'][0]['primitives']
        targets[lod] = target
        constraints[lod] = {
            'locked_vertices': sum(row['lockedVertices'] for row in rows),
            'primitives': len(rows),
            'retained_primitives': sum(row['triangles'] == row['original']['triangles'] for row in rows),
            'actual_triangles': sum(row['triangles'] for row in rows),
        }
        report.unlink()
        built[lod] = output

if base['triangles'] != summary(src)['triangles']:
    raise SystemExit('lod0: the cell cut changed the triangle count')
info = {'lod0': {'model': lod0.name, 'source': src.name, 'cells': n_cells, 'chunk_m': CHUNK,
                 **{k: base[k] for k in ('triangles', 'bytes')}}}
far = None
if MERGE and (WEB / 'furniture_lod2.glb').exists():
    sys.path.insert(0, str(Path(__file__).parent))
    import furn_far
    lj, lb = read_glb(WEB / 'furniture_lod2.glb')
    meshes = json.loads((WEB / 'manifest.json').read_text())['furniture_high']['meshes']
    fj, fdata, far = furn_far.merge(lj, lb, accessor, meshes, WEB, CHUNK, SUPER, DROP_PART_M)
    del lj, lb
    members = {n for ns in far['groups'].values() for n in ns}
    missing = sorted(set(base['nodes']) - members)
    if missing:   # a LOD0 cell no far mesh stands for would never be drawn (the viewer drops unknown cells)
        raise SystemExit(f'lod2 merge: {len(missing)} LOD0 cells missing, e.g. {missing[:3]}')
    write_glb(WEB / 'furniture_lod2.glb', fj, fdata)
    del fj, fdata
for lod in ERRORS:
    path = WEB / f'furniture_{lod}.glb'
    s = summary(path) if path.exists() else None
    if lod == 'lod2' and far is not None:
        # always delivered: its gain is the draw calls (one mesh per tile and super cell), not only triangles
        info[lod] = {'model': path.name, 'merged': True, 'max_error_m' if ABSOLUTE else 'max_error': ERRORS[lod],
                     'mode': MODES[lod].lstrip('-'), 'target_triangles': targets[lod], **constraints[lod],
                     'triangles': far['triangles'], 'bytes': s['bytes'], 'share': round(far['triangles'] / base['triangles'], 3),
                     'meshes': len(far['groups']), 'merged_tile_meshes': far['merged_tile_meshes'],
                     'own_material_meshes': far['own_material_meshes'], 'super_cells': SUPER,
                     'dropped_small_part_triangles': far['dropped_small_part_triangles'], 'drop_part_m': DROP_PART_M,
                     'groups': far['groups']}
        continue
    if s is None or s['triangles'] > MIN_SHARE * base['triangles']:
        # not worth a download: the slot points to LOD0 (web_opt.py / the viewer reuse that file)
        path.unlink(missing_ok=True)
        info[lod] = {'model': lod0.name, 'same_as': 'lod0', 'triangles': base['triangles'],
                     'share': round(s['triangles'] / base['triangles'], 3) if s else None,
                     'target_triangles': targets[lod], **constraints[lod]}
        continue
    # same cells and UV channels as LOD0, otherwise the LOD0 lightmap cannot be reused
    if s['nodes'] != base['nodes'] or s['uv'] != base['uv']:
        raise SystemExit(f'{lod}: node names or UV channels differ from LOD0')
    if s['triangles'] > base['triangles']:
        raise SystemExit(f'{lod}: more triangles than LOD0')
    info[lod] = {'model': f'furniture_{lod}.glb', 'max_error_m' if ABSOLUTE else 'max_error': ERRORS[lod],
                 'target_ratio': RATIO,
                 'target_triangles': targets[lod], **constraints[lod],
                 'mode': MODES[lod].lstrip('-'),
                 'triangles': s['triangles'], 'bytes': s['bytes'], 'share': round(s['triangles'] / base['triangles'], 3)}
def sloppy_glb(src, dst, ratio, err, tmp):
    """lod3 of the instanced products: every node of src simplified by pipeline/sloppy.mjs, attributes kept per vertex."""
    j, b = read_glb(src)
    nodes, blob = [], [struct.pack('<I', len(j['nodes']))]
    for node in j['nodes']:
        p = j['meshes'][node['mesh']]['primitives'][0]
        attrs = {k: accessor(j, b, v)[0].astype(np.float32) for k, v in p['attributes'].items()}
        idx = accessor(j, b, p['indices'])[0].reshape(-1).astype(np.uint32)
        pos = np.ascontiguousarray(attrs['POSITION'], np.float32)
        blob += [struct.pack('<IIff', len(pos), len(idx), ratio, err), pos.tobytes(), idx.tobytes()]
        nodes.append((node['name'], attrs))
    fin, fout = tmp / 'sloppy_in.bin', tmp / 'sloppy_out.bin'
    fin.write_bytes(b''.join(blob))
    r = subprocess.run(['node', str(Path(__file__).with_name('sloppy.mjs')), str(fin), str(fout)],
                       capture_output=True, text=True, env={**os.environ, 'EB_LOD_TOOL': str(TOOL)})
    if r.returncode:
        raise SystemExit('sloppy.mjs failed (inst lod3)\n' + r.stderr[-1500:])
    data, o, out = fout.read_bytes(), 0, []
    for name, attrs in nodes:
        n = struct.unpack_from('<I', data, o)[0]; o += 4
        idx = np.frombuffer(data, np.uint32, n, o); o += 4 * n
        used = np.unique(idx)
        remap = np.zeros(len(attrs['POSITION']), np.uint32); remap[used] = np.arange(len(used), dtype=np.uint32)
        out.append((name, {k: v[used] for k, v in attrs.items()}, remap[idx]))
    import furn_inst
    furn_inst.write_glb(dst, out)


# ---- instanced products (furn_inst.py): one shared geometry per product, LOD1 / LOD2 of it the same way.
# Positions are metres already (no node scale), so the errors go to the tool as they are.
inst_src = WEB / 'furniture_inst.glb'
if inst_src.exists():
    sys.path.insert(0, str(Path(__file__).parent))
    import furn_far
    import furn_inst
    ib = summary(inst_src)['triangles']
    inst = {'lod0': {'model': inst_src.name, 'triangles': ib}}
    with tempfile.TemporaryDirectory(dir=WEB) as tmp:
        stem = Path(tmp) / 'inst'
        prev = inst_src
        for level, lod in enumerate(('lod1', 'lod2', 'lod3'), start=1):
            target = max(1, int(ib * {1: RATIO, 2: LOD2_RATIO, 3: INST_FAR_RATIO}[level]))
            ratio = min(1.0, target / max(summary(prev)['triangles'], 1))
            err = {1: ERRORS['lod1'], 2: min(ERRORS['lod2'], INST_LOD2_ERROR), 3: INST_FAR_ERROR}[level]
            drop_m = INST_FAR_DROP_M if lod == 'lod3' else DROP_PART_M
            out = WEB / f'furniture_inst_{lod}.glb'
            if lod == 'lod3':
                sloppy_glb(prev, out, ratio, err, Path(tmp))
            else:
                r = subprocess.run(['node', str(script), str(prev), str(stem), str(err), '--codec=none', MODES[lod], NORMAL_WEIGHT,
                                    f'--target-ratio={ratio}', '--absolute-error'], capture_output=True, text=True, cwd=TOOL)
                if r.returncode:
                    raise SystemExit(f'geometry_glb.js failed (inst {lod})\n' + r.stderr[-1500:])
                os.replace(stem.with_name(f'inst.{round(err * 1e6)}ppm.glb'), out)
                stem.with_name('inst.json').unlink(missing_ok=True)
            # the next level simplifies this one before the merge below (merged far nodes are no valid tool input)
            raw = Path(tmp) / f'inst_{lod}_raw.glb'
            shutil.copyfile(out, raw)
            dropped, far_meshes = 0, {}
            # LOD2 / far: small parts dropped (drop_m > 0) and the opaque materials merged into one draw per product
            # (MERGE). The merge used to run only together with the part drop, so drop 0 left it out.
            if lod != 'lod1' and (drop_m > 0 or MERGE):
                ij, ib_ = read_glb(out)
                nodes = []
                for node in ij['nodes']:
                    p = ij['meshes'][node['mesh']]['primitives'][0]
                    attrs = {k: accessor(ij, ib_, v)[0].astype(np.float32) for k, v in p['attributes'].items()}
                    idx = accessor(ij, ib_, p['indices'])[0].reshape(-1).astype(np.uint32)
                    small = (furn_far.small_part_triangles(attrs['POSITION'].astype(np.float64), idx, drop_m)
                             if drop_m > 0 else np.zeros(len(idx) // 3, bool))
                    dropped += int(small.sum())
                    keep = idx.reshape(-1, 3)[~small]
                    if len(keep):
                        nodes.append((node['name'], attrs, keep.ravel()))
                del ij, ib_
                if MERGE:
                    # one draw call per product, tile and room at LOD2: its opaque materials merged, the base colour
                    # per vertex (COLOR_0, texture mean as in furn_far.py); blend / alpha / mirror / emission keep their own
                    groups_m = {m['name']: (g['name'], m.get('high') or {})
                                for g in json.loads((WEB / 'manifest.json').read_text())['furniture_inst']['groups'] for m in g['meshes']}
                    merged, keep_nodes = {}, []
                    for name, attrs, idx in nodes:
                        gname, h = groups_m.get(name, (None, {}))
                        if gname is None or furn_far.own_material(h):
                            keep_nodes.append((name, attrs, idx))
                            continue
                        col = furn_far.mean_color(WEB, h['color']) if h.get('color') else np.ones(3)
                        col = np.clip(col * np.asarray(h.get('color_factor') or (1, 1, 1), np.float64), 0, 1)
                        merged.setdefault(gname, []).append((name, attrs, idx, col))
                    for gname, parts in merged.items():
                        off, P, N, U1, C, I = 0, [], [], [], [], []
                        for name, attrs, idx, col in parts:
                            n_ = len(attrs['POSITION'])
                            P.append(attrs['POSITION']); N.append(attrs['NORMAL']); U1.append(attrs['TEXCOORD_1'])
                            C.append(np.repeat(col[None].astype(np.float32), n_, 0)); I.append(idx + off); off += n_
                        fname = f'{gname}_far'
                        keep_nodes.append((fname, {'POSITION': np.concatenate(P), 'NORMAL': np.concatenate(N),
                                                   'TEXCOORD_1': np.concatenate(U1), 'COLOR_0': np.concatenate(C)},
                                           np.concatenate(I)))
                        far_meshes[gname] = {'mesh': fname, 'members': [p[0] for p in parts]}
                    nodes = keep_nodes
                furn_inst.write_glb(out, nodes)
            s_ = summary(out)
            inst[lod] = {'model': out.name, 'max_error_m': err, 'triangles': s_['triangles'], 'share': round(s_['triangles'] / max(ib, 1), 3),
                         'mode': 'sloppy' if lod == 'lod3' else MODES[lod].lstrip('-'), 'target_triangles': target, 'dropped_small_part_triangles': dropped,
                         'far': far_meshes}
            prev = raw
    info['inst'] = inst
else:
    for n in ('furniture_inst_lod1.glb', 'furniture_inst_lod2.glb', 'furniture_inst_lod3.glb'):
        (WEB / n).unlink(missing_ok=True)
info.update(rules=RULES, lightmap='all LODs use the LOD0 lightmap on TEXCOORD_1', settings=SETTINGS)
(WEB / 'furniture_lods.json').write_text(json.dumps(info, indent=1))
print('FURN_LOD', json.dumps({k: {kk: v.get(kk) for kk in ('triangles', 'share', 'cells', 'meshes')} for k, v in info.items() if k.startswith('lod')}),
      round(time.perf_counter() - t0, 1), 's', flush=True)
