"""Repeated furniture as GPU instances (one geometry, many placements) for the web.

The office 1p-kTB62TB6DyX4 (2026-11-25) places 31 products 628 times: 17.8 M of its 19.8 M furniture triangles
are copies of 0.73 M. The bake still runs on the joined mesh (every placement gets its own lightmap block);
only the web export changes. A placement (lm_piece) joins a group when its loops match the group's first
placement exactly in order, material, render UV and model lightmap UV (UV2_Model), its positions are an affine
copy of the first one (<= POS_TOL), and its atlas UV is UV2_Model x (su, sv) + (ou, ov) inside one tile
(lm_repack.py places a model's UV2 by scale / offset only). Anything else stays in the joined mesh.

Per group the first placement becomes the shared geometry (centred, glTF metres, Y up); per placement the viewer
gets the 4x4 matrix, lm = (su, sv, ou, ov) and the lightmap tile:  atlas = UV2 * lm.xy + lm.zw.
TEXCOORD_1 of the shared geometry is UV2_Model with the web inset (lm_uv_inset.py) applied in model UV units.
Products with a mirror material are not instanced (their reflection is captured per mesh).
extract(...) is called by furn_web.py before the split. Off with EB_FURN_INSTANCE=0.
"""
import hashlib
import json
import os
import struct
import time

import numpy as np

POS_TOL = 2e-3          # scene units (0.1 m): 0.2 mm
UV_TOL = 2e-5           # tile units: 0.08 px of a 4096 sheet
MIN_COPIES = int(os.environ.get('EB_FURN_INSTANCE_MIN', '2'))
C4 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], np.float64)   # Blender Z-up -> glTF Y-up


def _is_mirror(h):
    return bool(h) and h.get('metal', 0) > 0.9 and h.get('rough', 1) < 0.1 and not h.get('blend') and h.get('alpha', 1) >= 0.9


def _island_inset(uv, tri, d):
    """lm_uv_inset.py on one mesh: islands joined by shared UV points, bbox shrunk by d per side (<= 1/4 width)."""
    q = np.round(uv * 1e6).astype(np.int64)
    _, pid = np.unique(q, axis=0, return_inverse=True)
    pid = pid.ravel()
    lab = np.arange(pid.max() + 1)
    a, b, c = pid[tri[:, 0]], pid[tri[:, 1]], pid[tri[:, 2]]
    for _ in range(500):
        old = lab.copy()
        m = np.minimum(np.minimum(lab[a], lab[b]), lab[c])
        np.minimum.at(lab, a, m); np.minimum.at(lab, b, m); np.minimum.at(lab, c, m)
        lab = lab[lab]
        if np.array_equal(lab, old):
            break
    isl = np.unique(lab[pid], return_inverse=True)[1].ravel()
    n = isl.max() + 1
    lo = np.full((n, 2), np.inf); hi = np.full((n, 2), -np.inf)
    np.minimum.at(lo, isl, uv); np.maximum.at(hi, isl, uv)
    cen, half = (lo + hi) / 2, (hi - lo) / 2
    dd = np.minimum(np.broadcast_to(np.asarray(d, np.float64), half.shape), half / 2)   # width / 4 = half / 2
    k = np.where(half > 0, (half - dd) / np.maximum(half, 1e-12), 1.0)
    return (cen[isl] + (uv - cen[isl]) * k[isl]).astype(np.float32)


def write_glb(path, nodes):
    """nodes: list of (name, {attr: float32 array}, uint32 indices). One mesh / primitive per node, no material."""
    j = {'asset': {'version': '2.0', 'generator': 'editor-bake furn_inst.py'}, 'scene': 0,
         'scenes': [{'nodes': list(range(len(nodes)))}], 'nodes': [], 'meshes': [], 'accessors': [], 'bufferViews': []}
    data = bytearray()
    typ = {1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4'}

    def put(arr, comp, target, minmax=False):
        while len(data) % 4:
            data.append(0)
        raw = np.ascontiguousarray(arr).tobytes()
        j['bufferViews'].append({'buffer': 0, 'byteOffset': len(data), 'byteLength': len(raw), 'target': target})
        data.extend(raw)
        w = 1 if arr.ndim == 1 else arr.shape[1]
        acc = {'bufferView': len(j['bufferViews']) - 1, 'componentType': comp, 'count': len(arr), 'type': typ[w]}
        if minmax:
            acc['min'], acc['max'] = arr.min(0).tolist(), arr.max(0).tolist()
        j['accessors'].append(acc)
        return len(j['accessors']) - 1

    for name, attrs, idx in nodes:
        prim = {'attributes': {k: put(v.astype(np.float32), 5126, 34962, k == 'POSITION') for k, v in attrs.items()},
                'indices': put(idx.astype(np.uint32), 5125, 34963), 'mode': 4}
        j['meshes'].append({'name': name, 'primitives': [prim]})
        j['nodes'].append({'name': name, 'mesh': len(j['meshes']) - 1})
    while len(data) % 4:
        data.append(0)
    j['buffers'] = [{'byteLength': len(data)}]
    js = json.dumps(j, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    with open(path, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(data)))
        f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack('<II', len(data), 0x004E4942)); f.write(data)


def extract(me, atlas_uv, face_tile, mat_index, render_uv, high, unit, web, prefix, tile_px=4096.0, inset_px=0.0):
    """Find the instanced placements of the joined furniture mesh `me` and write <web>/furniture_inst.glb.

    atlas_uv: per-loop tile-local lightmap UV (furn_web.py), face_tile: 0-based tile per face, render_uv: per-loop
    TEXCOORD_0 source, high: material index -> manifest material. Returns (face mask of instanced faces, manifest).
    """
    nf = len(me.polygons)
    t0 = time.perf_counter()
    tick = lambda what: print('FURN_INST_T', what, f'{time.perf_counter() - t0:.1f}s', flush=True)
    drop = np.zeros(nf, bool)
    if os.environ.get('EB_FURN_INSTANCE', '1') != '1' or 'lm_piece' not in me.attributes or 'UV2_Model' not in me.uv_layers:
        return drop, None
    pid = np.empty(nf, np.int32); me.attributes['lm_piece'].data.foreach_get('value', pid)
    ls = np.empty(nf, np.int64); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
    nl = len(me.loops)
    lv = np.empty(nl, np.int32); me.loops.foreach_get('vertex_index', lv)
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    m2 = np.empty(nl * 2, np.float32); me.uv_layers['UV2_Model'].data.foreach_get('uv', m2); m2 = m2.reshape(-1, 2)

    order = np.argsort(pid, kind='stable')
    bounds = np.flatnonzero(np.diff(pid[order])) + 1
    pieces = np.split(order, bounds)
    info = []                                       # per piece: faces, loops, key
    for faces in pieces:
        if len(faces) > 1 and not np.all(np.diff(faces) == 1):
            continue                                # not one contiguous block: leave it joined
        f0, f1 = faces[0], faces[-1]
        loops = slice(int(ls[f0]), int(ls[f1] + lt[f1]))
        tiles = np.unique(face_tile[faces])
        if len(tiles) != 1:
            continue
        hk = hashlib.sha1()
        for arr in (lt[faces], mat_index[faces], np.round(m2[loops] * 2 ** 20).astype(np.int32),
                    np.round(render_uv[loops] * 2 ** 16).astype(np.int32), lv[loops] - lv[loops].min()):
            hk.update(np.ascontiguousarray(arr).tobytes())
        info.append((faces, loops, int(tiles[0]), hk.hexdigest()))
    tick(f'keys {len(info)} pieces')
    by_key = {}
    for p in info:
        by_key.setdefault(p[3], []).append(p)
    groups = [g for g in by_key.values() if len(g) >= MIN_COPIES
              and not any(_is_mirror(high.get(int(mi))) for mi in np.unique(mat_index[g[0][0]]))]
    if not groups:
        return drop, None

    tick(f'groups {len(groups)}')
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tl = np.empty(nt * 3, np.int32); me.loop_triangles.foreach_get('loops', tl); tl = tl.reshape(-1, 3)
    tp = np.empty(nt, np.int32); me.loop_triangles.foreach_get('polygon_index', tp)
    tri_order = np.argsort(tp, kind='stable')
    tri_start = np.searchsorted(tp[tri_order], np.arange(nf + 1))
    cn = np.empty(nl * 3, np.float32); me.corner_normals.foreach_get('vector', cn); cn = cn.reshape(-1, 3)
    tick('triangles + normals')

    nodes, out_groups, stats = [], [], {'groups': 0, 'placements': 0, 'rejected': 0, 'triangles_shared': 0, 'triangles_placed': 0}
    pick = {int(x) for x in os.environ.get('EB_FURN_INSTANCE_PICK', '').split(',') if x.strip()}   # trial: only these groups
    for gi, g in enumerate(sorted(groups, key=lambda g: -len(g) * len(g[0][0]))):
        if pick and gi not in pick:
            continue
        faces_c, loops_c, _, _ = g[0]
        pc = co[lv[loops_c]].astype(np.float64)
        centre = (pc.min(0) + pc.max(0)) / 2
        X = np.c_[pc - centre, np.ones(len(pc))]
        sample = np.linspace(0, len(pc) - 1, min(len(pc), 4096)).astype(np.int64)
        mc = m2[loops_c].astype(np.float64)
        placed = []
        for faces, loops, tile, _ in g:
            pi = co[lv[loops]].astype(np.float64)
            A, *_ = np.linalg.lstsq(X[sample], pi[sample], rcond=None)          # 4 x 3
            if np.abs(X @ A - pi).max() > POS_TOL:
                stats['rejected'] += 1
                continue
            uv = atlas_uv[loops].astype(np.float64)
            lm = []
            for ax in (0, 1):
                B = np.c_[mc[:, ax], np.ones(len(mc))]
                s, *_ = np.linalg.lstsq(B, uv[:, ax], rcond=None)
                if np.abs(B @ s - uv[:, ax]).max() > UV_TOL:
                    lm = None
                    break
                lm.append(s)
            if lm is None:
                stats['rejected'] += 1
                continue
            Mb = np.eye(4); Mb[:3, :3] = A[:3].T; Mb[:3, 3] = A[3]       # centred local -> Blender world
            S = np.diag([unit, unit, unit, 1.0])
            Mg = C4 @ S @ Mb @ np.linalg.inv(S) @ np.linalg.inv(C4)
            placed.append((faces, tile, Mg, (lm[0][0], lm[1][0], lm[0][1], lm[1][1])))
        if len(placed) < MIN_COPIES:
            continue
        for faces, *_ in placed:
            drop[faces] = True
        # shared geometry: the first placement, centred, per material; triangles of its faces
        tris = tri_order[tri_start[faces_c[0]]:tri_start[faces_c[-1] + 1]]
        tri_loops = tl[tris]
        tri_mat = mat_index[tp[tris]]
        su = float(np.mean([p[3][0] for p in placed])); sv = float(np.mean([p[3][1] for p in placed]))
        meshes = []
        for mi in np.unique(tri_mat):
            sel = tri_loops[tri_mat == mi]
            used, inv = np.unique(sel.ravel(), return_inverse=True)
            P = (co[lv[used]].astype(np.float64) - centre) * unit
            N = cn[used].astype(np.float64)
            ln = np.linalg.norm(N, axis=1, keepdims=True)
            N = np.where(ln > 1e-6, N / np.maximum(ln, 1e-12), (0.0, 0.0, 1.0))   # degenerate faces: glTF needs unit normals
            uv1 = m2[used].copy()
            if inset_px > 0:
                d = np.array([inset_px / (tile_px * max(su, 1e-9)), inset_px / (tile_px * max(sv, 1e-9))])
                uv1 = _island_inset(uv1.astype(np.float64), inv.reshape(-1, 3), d)
            attrs = {'POSITION': np.c_[P[:, 0], P[:, 2], -P[:, 1]], 'NORMAL': np.c_[N[:, 0], N[:, 2], -N[:, 1]],
                     'TEXCOORD_0': np.c_[render_uv[used, 0], 1 - render_uv[used, 1]],
                     'TEXCOORD_1': np.c_[uv1[:, 0], 1 - uv1[:, 1]]}
            name = f'inst_g{gi}_m{int(mi)}'
            nodes.append((name, attrs, inv.reshape(-1, 3).ravel()))
            meshes.append({'name': name, 'material': prefix, 'high': high.get(int(mi))})
            stats['triangles_shared'] += len(sel)
        Pg = np.c_[(pc[:, 0] - centre[0]), (pc[:, 2] - centre[2]), -(pc[:, 1] - centre[1])] * unit
        radius = float(np.linalg.norm(Pg, axis=1).max())
        out_groups.append({'name': f'inst_g{gi}', 'radius': radius, 'meshes': meshes, 'instances': [
            {'m': [round(float(v), 7) for v in Mg.T.ravel()], 'lm': [round(float(v), 8) for v in lm], 'tile': 1001 + tile}
            for _, tile, Mg, lm in placed]})
        stats['groups'] += 1
        tick(f'group {gi}: {len(placed)} placements')
        stats['placements'] += len(placed)
        stats['triangles_placed'] += len(tris) * len(placed)
    if not out_groups:
        return drop, None
    write_glb(web / 'furniture_inst.glb', nodes)
    stats['faces_removed'] = int(drop.sum())
    return drop, {'model': 'furniture_inst.glb', 'inset_px': inset_px, 'stats': stats, 'groups': out_groups}
