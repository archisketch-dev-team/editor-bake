"""Triangle-level comparison of two GLBs (old bpy separate vs numpy split).
Per mesh: every triangle's 3 corners (position, normal, TEXCOORD_0, TEXCOORD_1) are put in
a canonical order (corners sorted, triangles sorted by position) and compared."""
import json, struct, sys
import numpy as np

CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def load(p):
    b = open(p, 'rb').read()
    jl = struct.unpack_from('<I', b, 12)[0]
    g = json.loads(b[20:20 + jl])
    bin0 = 20 + jl + 8
    def acc(i):
        a = g['accessors'][i]; bv = g['bufferViews'][a['bufferView']]
        off = bin0 + bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        n = NC[a['type']]; dt = CT[a['componentType']]
        stride = bv.get('byteStride')
        if stride and stride != n * np.dtype(dt).itemsize:
            raw = np.frombuffer(b, np.uint8, a['count'] * stride, off).reshape(-1, stride)
            return raw[:, :n * np.dtype(dt).itemsize].copy().view(dt).reshape(-1, n)
        return np.frombuffer(b, dt, a['count'] * n, off).reshape(-1, n).astype(np.float64 if dt == np.float32 else np.int64)
    out = {}
    for node in g['nodes']:
        if 'mesh' not in node:
            continue
        m = g['meshes'][node['mesh']]
        tris = []
        mats = []
        for pr in m['primitives']:
            A = pr['attributes']
            idx = acc(pr['indices']).ravel()
            cols = [acc(A['POSITION']), acc(A['NORMAL']), acc(A['TEXCOORD_0']), acc(A['TEXCOORD_1'])]
            corner = np.concatenate([c[idx] for c in cols], 1).reshape(-1, 3, 10)
            tris.append(corner)
            mats.append(pr.get('material'))
        out[node['name']] = (np.concatenate(tris), mats)
    return out


def canon(t):
    k = np.round(t[:, :, :3], 4)
    o = np.lexsort((k[:, :, 2], k[:, :, 1], k[:, :, 0]), axis=-1) if False else None
    # sort corners inside a triangle by position, then triangles
    key = k[:, :, 0] * 1e6 + k[:, :, 1] * 1e3 + k[:, :, 2]
    ci = np.argsort(key, axis=1)
    t = np.take_along_axis(t, ci[:, :, None], 1)
    kk = np.concatenate([np.round(t[:, :, :3], 4).reshape(len(t), -1),
                         np.round(t[:, :, 3:6].sum(1), 0)], 1)   # coarse normal breaks ties of back-to-back pairs
    order = np.lexsort(kk.T[::-1])
    return t[order]


a, b = load(sys.argv[1]), load(sys.argv[2])
worst = {'pos': 0, 'nrm': 0, 'uv0': 0, 'uv1': 0}
bad = []
for name, (ta, ma) in a.items():
    tb, mb = b[name]
    if ta.shape != tb.shape:
        bad.append((name, 'tri count', ta.shape[0], tb.shape[0])); continue
    ca, cb = canon(ta), canon(tb)
    d = np.abs(ca - cb)
    m = {'pos': d[:, :, 0:3].max(), 'nrm': d[:, :, 3:6].max(), 'uv0': d[:, :, 6:8].max(), 'uv1': d[:, :, 8:10].max()}
    for k in worst:
        worst[k] = max(worst[k], float(m[k]))
    if m['nrm'] > 1e-2 or m['uv0'] > 1e-4 or m['uv1'] > 1e-4 or m['pos'] > 1e-4:
        P = ca[:, :, 0:3]
        ar = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
        mis = d[:, :, 3:6].max((1, 2)) > 1e-2
        bad.append((name, {k: round(float(v), 5) for k, v in m.items()},
                    'nrm>0.01 share', round(float(mis.mean()), 4), 'mismatch area share', round(float(ar[mis].sum() / max(ar.sum(), 1e-12)), 6),
                    'mismatch tri area median', float(np.median(ar[mis])) if mis.any() else None, 'all median', float(np.median(ar))))
tot_mis = sum(1 for _ in [])
print('TRICMP', json.dumps({'meshes': len(a), 'worst': worst, 'meshes_over_tol': len(bad),
                            'mismatch_area_share_max': max([e[5] for e in bad if len(e) > 5] or [0]), 'examples': bad[:6]}), flush=True)
