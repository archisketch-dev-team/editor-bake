"""LOD2 for far views: the simplified LOD2 cells merged into a few draw calls.

Zoomed out on the 19 M-face office (1p-kTB62TB6DyX4, 2026-11-25) the viewer drew 9,819 meshes with 830
materials and 688 textures; the frame cost is the draw calls, not the triangles. LOD2 only shows a cell
below 10 % (mobile 15 %) of the viewport height, where texture detail is not visible, so here:

- Opaque materials of one lightmap tile in one SUPER cell (2 x 2 x 2 LOD cells) become ONE mesh. Their
  base colour is the texture's mean (linear) x colour factor per vertex (COLOR_0), so this level reads no
  material texture, only the tile's lightmap (TEXCOORD_1, unchanged).
- Materials whose look is not a flat colour (blend / alpha texture / mirror / emission) keep their own
  material: their cells are merged per (mesh, super cell) instead.
- Positions and normals are baked into world space (one identity node per merged mesh).
- Loose parts under drop_part_m (EB_LOD2_DROP_PART_M, 5 cm) are left out: about 1 px where LOD2 is shown,
  13.7 % of the office's triangles. The simplifier cannot reduce them (their open borders stay locked).

groups (name of a merged mesh -> the LOD0 / LOD1 cell nodes it stands for) lets the viewer switch a super
cell as a whole: it shows the merged mesh, or the members at LOD1 / LOD0. Members are whole cells, so a
super cell ends on the same cut edges as its members (no holes between levels).
Run from furn_lod.py: merge(j, bin_, accessor, manifest_meshes, web, chunk_m, super_cells).
"""
import json
from pathlib import Path

import numpy as np

COMPONENT = {np.dtype(np.float32): 5126, np.dtype(np.uint32): 5125}


def small_part_triangles(pos, idx, limit):
    """Mask of the triangles in loose parts (welded by position) whose bounding-box diagonal is under limit."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    _, pid = np.unique(np.round(pos / 1e-5).astype(np.int64), axis=0, return_inverse=True)
    pid = pid.ravel()
    t = pid[idx.astype(np.int64)].reshape(-1, 3)
    nv = int(pid.max()) + 1
    g = coo_matrix((np.ones(2 * len(t), np.int8), (np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]])), shape=(nv, nv))
    nc, lab = connected_components(g, directed=False)
    upos = np.zeros((nv, 3)); upos[pid] = pos
    mn = np.full((nc, 3), np.inf); mx = np.full((nc, 3), -np.inf)
    np.minimum.at(mn, lab, upos); np.maximum.at(mx, lab, upos)
    small = np.linalg.norm(mx - mn, axis=1) < limit
    return small[lab[t[:, 0]]]


def _lin(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


_MEAN = {}


def mean_color(web, path):
    """Mean linear RGB of a colour texture (alpha-weighted, so cut-out pixels do not darken it)."""
    if path not in _MEAN:
        from PIL import Image
        with Image.open(web / path) as im:
            im.draft('RGB', (64, 64))
            im = im.convert('RGBA')
            im.thumbnail((64, 64), Image.BOX)
            a = np.asarray(im, np.float64) / 255.0
        w = a[..., 3:4]
        _MEAN[path] = (_lin(a[..., :3]) * w).sum((0, 1)) / max(float(w.sum()), 1e-6)
    return _MEAN[path]


def own_material(h):
    """True when the material must keep its textures / shading at LOD2."""
    return bool(h.get('blend') or h.get('alpha_tex') or (h.get('metal', 0) > 0.9 and h.get('rough', 1) < 0.1)
                or h.get('emit') or max(h.get('emit_color') or [0]) > 0 or h.get('alpha', 1) < 0.99)


def merge(j, bin_, accessor, manifest_meshes, web, chunk_m, super_cells=2, drop_part_m=0.0):
    web = Path(web)
    dropped = 0
    by_name = {m['name']: m for m in manifest_meshes}
    parts = {}                                     # key -> list of (node name, arrays)
    for ni in j['scenes'][j.get('scene', 0)]['nodes']:
        node = j['nodes'][ni]
        name = node['name']
        base = name.split('__c')[0]
        info = by_name.get(base)
        if info is None:
            raise SystemExit(f'furn_far: {base} not in the manifest')
        p = j['meshes'][node['mesh']]['primitives'][0]
        idx = accessor(j, bin_, p['indices'])[0].reshape(-1).astype(np.uint32)
        if not len(idx):
            continue
        s = np.asarray(node.get('scale', (1, 1, 1)), np.float64)
        t = np.asarray(node.get('translation', (0, 0, 0)), np.float64)
        A = p['attributes']
        pos = accessor(j, bin_, A['POSITION'])[0].astype(np.float64) * s + t
        nrm = accessor(j, bin_, A['NORMAL'])[0].astype(np.float64) / s if 'NORMAL' in A else None
        if nrm is not None:
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        cell_idx = idx
        if drop_part_m > 0:
            small = small_part_triangles(pos, idx, drop_part_m)
            dropped += int(small.sum())
            idx = idx.reshape(-1, 3)[~small].reshape(-1)
        if '__c' in name:
            cell = np.array([int(v) for v in name.split('__c')[1].split('_')])
        else:                                      # a mesh inside one cell keeps its own name (furn_lod.cut_cells)
            cell = np.floor(pos[cell_idx].reshape(-1, 3, 3).mean(1).mean(0) / chunk_m).astype(int)
        sc = tuple(np.floor_divide(cell, super_cells).tolist())
        h = info.get('high') or {}
        keep = own_material(h)
        arr = {'POSITION': pos.astype(np.float32), 'TEXCOORD_1': accessor(j, bin_, A['TEXCOORD_1'])[0].astype(np.float32)}
        if nrm is not None:
            arr['NORMAL'] = nrm.astype(np.float32)
        if keep:
            if 'TEXCOORD_0' in A:
                arr['TEXCOORD_0'] = accessor(j, bin_, A['TEXCOORD_0'])[0].astype(np.float32)
            key = ('m', base, sc)
        else:
            col = mean_color(web, h['color']) if h.get('color') else np.ones(3)
            col = col * np.asarray(h.get('color_factor') or (1, 1, 1), np.float64)
            arr['COLOR_0'] = np.repeat(np.clip(col, 0, 1)[None].astype(np.float32), len(pos), 0)
            key = ('t', int(info['tile']), sc)
        # a cell whose parts were all small still belongs to its super cell (its members must be listed)
        parts.setdefault(key, []).append((name, arr, idx, cell_idx))

    out = {'asset': j['asset'], 'scene': 0, 'scenes': [{'name': 'Scene', 'nodes': []}],
           'nodes': [], 'meshes': [], 'accessors': [], 'bufferViews': []}
    data = bytearray()

    def put(a, typ, target, minmax=False):
        while len(data) % 4:
            data.append(0)
        raw = np.ascontiguousarray(a).tobytes()
        out['bufferViews'].append({'buffer': 0, 'byteOffset': len(data), 'byteLength': len(raw), 'target': target})
        data.extend(raw)
        acc = {'bufferView': len(out['bufferViews']) - 1, 'componentType': COMPONENT[a.dtype], 'count': len(a), 'type': typ}
        if minmax:
            acc['min'], acc['max'] = a.min(0).tolist(), a.max(0).tolist()
        out['accessors'].append(acc)
        return len(out['accessors']) - 1

    groups, tris, kinds = {}, 0, {'t': 0, 'm': 0}
    for key in sorted(parts, key=str):
        items = parts[key]
        if not sum(len(i) for _, _, i, _ in items):
            # every part of this mesh was small: keep them, a far mesh must exist for its members
            dropped -= sum(len(c) // 3 for _, _, _, c in items)
            items = [(n, a, c, c) for n, a, _, c in items]
        names = sorted({k for k in items[0][1]} & set.intersection(*[set(a) for _, a, _, _ in items]))
        off, idx_all, cols = 0, [], {k: [] for k in names}
        for _, a, idx, _ in items:
            idx_all.append(idx + off)
            off += len(a['POSITION'])
            for k in names:
                cols[k].append(a[k])
        kind, ident, sc = key
        name = (f'far_t{ident}' if kind == 't' else f'far_m__{ident}') + f'__s{sc[0]}_{sc[1]}_{sc[2]}'
        typ = {'POSITION': 'VEC3', 'NORMAL': 'VEC3', 'COLOR_0': 'VEC3', 'TEXCOORD_0': 'VEC2', 'TEXCOORD_1': 'VEC2'}
        prim = {'attributes': {k: put(np.concatenate(cols[k]), typ[k], 34962, minmax=k == 'POSITION') for k in names},
                'indices': put(np.concatenate(idx_all), 'SCALAR', 34963), 'mode': 4}
        out['meshes'].append({'name': name, 'primitives': [prim]})
        out['nodes'].append({'name': name, 'mesh': len(out['meshes']) - 1})
        out['scenes'][0]['nodes'].append(len(out['nodes']) - 1)
        groups[name] = sorted(n for n, _, _, _ in items)
        tris += sum(len(i) for i in idx_all) // 3
        kinds[kind] += 1
    return out, data, {'groups': groups, 'triangles': tris, 'dropped_small_part_triangles': dropped,
                       'drop_part_m': drop_part_m, 'merged_tile_meshes': kinds['t'],
                       'own_material_meshes': kinds['m'], 'super_cells': super_cells}


if __name__ == '__main__':
    print(json.dumps({'module': 'furn_far', 'run': 'from furn_lod.py'}))
