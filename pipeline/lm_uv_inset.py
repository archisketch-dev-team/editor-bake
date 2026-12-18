"""Shrink every lightmap UV island (TEXCOORD_1) of a web GLB a few texels towards its centre, after the bake.
The web reads the lightmap with bilinear filtering and mipmaps; at an island's rim it mixes the padding and,
after the 4096 -> 2048 downscale (8 px island gap -> 4 px), the neighbouring island: light walls and cabinet
edges showed white / dark rims (2026-11-18). Pulling the UV in by EB_LM_UV_INSET_PX texels of the baked sheet
keeps the samples inside the island's own texels. The bake and the sheets do not change.
Island = triangles joined by shared TEXCOORD_1 points (rounded to 1e-6) within one lightmap tile, over all
meshes of the GLB (a lightmap island can span several materials). Per island the UV is scaled about its
bounding-box centre, per axis, so each bbox side moves in by the inset (an island narrower than 4 x inset
moves in by a quarter of its width only).
Run: python3 lm_uv_inset.py <file.glb> <inset_px> [tile_px=4096]   (in place; float32 TEXCOORD_1, tile-local UV,
     tile from the mesh name suffix _t<tile>)"""
import json, re, struct, sys
import numpy as np

path, inset_px = sys.argv[1], float(sys.argv[2])
tile_px = float(sys.argv[3]) if len(sys.argv) > 3 else 4096.0
b = bytearray(open(path, 'rb').read())
n = struct.unpack_from('<I', b, 12)[0]
j = json.loads(bytes(b[20:20 + n])); bin0 = 20 + n + 8
items = []                     # (accessor index, tile, uv array, offset)
seen = set()
for m in j['meshes']:
    mt = re.search(r'_t(\d{4})', m.get('name', ''))
    tile = int(mt.group(1)) if mt else 1001
    for pr in m['primitives']:
        ai = pr['attributes'].get('TEXCOORD_1')
        if ai is None or ai in seen:
            continue
        seen.add(ai)
        a = j['accessors'][ai]; bv = j['bufferViews'][a['bufferView']]
        if a['componentType'] != 5126 or bv.get('byteStride', 8) != 8:
            raise SystemExit(f'{path}: TEXCOORD_1 of {m.get("name")} is not tightly packed float32 (run before gltfpack)')
        off = bin0 + bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        uv = np.frombuffer(bytes(b[off:off + a['count'] * 8]), np.float32).reshape(-1, 2).astype(np.float64)
        ia = pr.get('indices')
        if ia is None:
            idx = np.arange(a['count']).reshape(-1, 3)
        else:
            A = j['accessors'][ia]; V = j['bufferViews'][A['bufferView']]
            dt = {5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[A['componentType']]
            o2 = bin0 + V.get('byteOffset', 0) + A.get('byteOffset', 0)
            idx = np.frombuffer(bytes(b[o2:o2 + A['count'] * np.dtype(dt).itemsize]), dt).astype(np.int64).reshape(-1, 3)
        items.append((ai, tile, uv, off, idx))
# global point ids: (tile, rounded uv)
keys = np.concatenate([np.column_stack([np.full(len(it[2]), it[1]), np.round(it[2] * 1e6)]) for it in items]).astype(np.int64)
_, pid = np.unique(keys, axis=0, return_inverse=True); pid = pid.ravel()
base = np.cumsum([0] + [len(it[2]) for it in items])
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
E = []
for k, it in enumerate(items):
    t = pid[it[4] + base[k]]
    E.append(np.concatenate([t[:, [0, 1]], t[:, [1, 2]]]))
E = np.concatenate(E)
npnt = int(pid.max()) + 1
_, root = connected_components(coo_matrix((np.ones(len(E), np.int8), (E[:, 0], E[:, 1])), shape=(npnt, npnt)), directed=False)
isl = root[pid]
nis = int(root.max()) + 1
allu = np.concatenate([it[2] for it in items])
lo = np.full((nis, 2), np.inf); hi = np.full((nis, 2), -np.inf)
np.minimum.at(lo, isl, allu); np.maximum.at(hi, isl, allu)
c = (lo + hi) / 2; half = (hi - lo) / 2
d = np.minimum(inset_px / tile_px, half / 2)                 # at most a quarter of the island width per side
s = np.where(half > 0, (half - d) / np.maximum(half, 1e-12), 1.0)
new = c[isl] + (allu - c[isl]) * s[isl]
for k, it in enumerate(items):
    ai, _, uv, off, _ = it
    out = new[base[k]:base[k + 1]].astype(np.float32)
    b[off:off + len(out) * 8] = out.tobytes()
    acc = j['accessors'][ai]; acc['min'], acc['max'] = out.min(0).tolist(), out.max(0).tolist()
js = json.dumps(j, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
body = bytes(b[20 + n:])
open(path, 'wb').write(struct.pack('<III', 0x46546C67, 2, 20 + len(js) + len(body)) + struct.pack('<II', len(js), 0x4E4F534A) + js + body)
ni = len(np.unique(isl))
print('LM_UV_INSET', path, json.dumps({'islands': int(ni), 'inset_px': inset_px, 'tile_px': tile_px,
      'islands_reduced_inset': int((d[np.unique(isl)] < inset_px / tile_px - 1e-12).any(1).sum())}), flush=True)
