"""space.glb + manifest.json for the UDIM space lightmap layout of space_repack.py (SPACE_PACK=udim).
Each space mesh (one per material, tile 1001 grid layout) is split into one mesh per new lightmap tile,
named <mesh>_t<tile> like the furniture meshes; TEXCOORD_1 becomes the tile-local packed UV. The GLB vertex
UV is matched to the grid UV of the loops in SPACE_UV_CACHE (glTF v = 1 - Blender v).
Run: python3 space_glb_udim.py <web_dir> <space_uv_pack.npz>   (rewrites <web>/space.glb and manifest.json)"""
import json, struct, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

web, cache = Path(sys.argv[1]), sys.argv[2]
z = np.load(cache)
grid = z['grid'].astype(np.float64).copy(); grid[:, 1] = 1 - grid[:, 1]
new, tiles = z['new'].astype(np.float64), z['tiles']
tree = cKDTree(grid)
b = (web / 'space.glb').read_bytes()
n = struct.unpack_from('<I', b, 12)[0]
j = json.loads(b[20:20 + n]); bin0 = 20 + n + 8
DT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def read(ai):
    a = j['accessors'][ai]; bv = j['bufferViews'][a['bufferView']]
    dt = np.dtype(DT[a['componentType']]); nc = NC[a['type']]
    if bv.get('byteStride', dt.itemsize * nc) != dt.itemsize * nc:
        raise SystemExit('interleaved buffer views are not supported')
    off = bin0 + bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    return np.frombuffer(b, dt, a['count'] * nc, off).reshape(a['count'], nc) if nc > 1 else np.frombuffer(b, dt, a['count'], off)


out_bin, views, accs, meshes, nodes = bytearray(), [], [], [], []


def add(arr, target, kind):
    arr = np.ascontiguousarray(arr)
    while len(out_bin) % 4:
        out_bin.append(0)
    views.append({'buffer': 0, 'byteOffset': len(out_bin), 'byteLength': arr.nbytes, 'target': target})
    out_bin.extend(arr.tobytes())
    a = {'bufferView': len(views) - 1, 'componentType': {np.float32: 5126, np.uint32: 5125}[arr.dtype.type],
         'count': len(arr), 'type': kind}
    if kind == 'VEC3' or kind == 'VEC2':
        a['min'], a['max'] = arr.min(0).tolist(), arr.max(0).tolist()
    accs.append(a)
    return len(accs) - 1


worst = 0.0
renames = {}                                    # old mesh name -> [(new name, tile)]
for node in j['nodes']:
    m = j['meshes'][node['mesh']]
    name = m.get('name') or node.get('name')
    for pr in m['primitives']:
        at = {k: read(v) for k, v in pr['attributes'].items()}
        idx = read(pr['indices']).astype(np.int64).reshape(-1, 3)
        d, li = tree.query(at['TEXCOORD_1'].astype(np.float64))
        worst = max(worst, float(d.max()))
        vt = tiles[li]
        nu = new[li].copy()
        ft = vt[idx[:, 0]]
        if (vt[idx[:, 1]] != ft).any() or (vt[idx[:, 2]] != ft).any():
            raise SystemExit(f'{name}: a triangle spans two lightmap tiles')
        for t in sorted(set(ft.tolist())):
            tri = idx[ft == t]
            used = np.unique(tri); remap = np.full(len(vt), -1, np.int64); remap[used] = np.arange(len(used))
            loc = nu[used] - [(t - 1001) % 10, (t - 1001) // 10]
            loc[:, 1] = 1 - loc[:, 1]
            attrs = {}
            for k_, v in at.items():
                attrs[k_] = add((loc if k_ == 'TEXCOORD_1' else v[used]).astype(np.float32), 34962, 'VEC2' if v.shape[1] == 2 else 'VEC3')
            ia = add(remap[tri].astype(np.uint32).ravel(), 34963, 'SCALAR')
            new_name = name.replace('_t1001', f'_t{t}')
            meshes.append({'name': new_name, 'primitives': [{'attributes': attrs, 'indices': ia, 'mode': pr.get('mode', 4)}]})
            nodes.append({'name': new_name, 'mesh': len(meshes) - 1, **{k: node[k] for k in ('translation', 'rotation', 'scale', 'matrix') if k in node}})
            renames.setdefault(name, []).append((new_name, t))
if worst > 2e-5:
    raise SystemExit(f'space.glb TEXCOORD_1 is {worst:.2e} away from the cached grid UV (other layout?)')
out = {k: v for k, v in j.items() if k not in ('meshes', 'nodes', 'accessors', 'bufferViews', 'buffers', 'scenes', 'scene')}
out.update(meshes=meshes, nodes=nodes, accessors=accs, bufferViews=views, buffers=[{'byteLength': len(out_bin)}],
           scenes=[{'nodes': list(range(len(nodes)))}], scene=0)
js = json.dumps(out, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
while len(out_bin) % 4:
    out_bin.append(0)
glb = struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(out_bin)) + struct.pack('<II', len(js), 0x4E4F534A) + js \
    + struct.pack('<II', len(out_bin), 0x004E4942) + bytes(out_bin)
(web / 'space.glb').write_bytes(glb)
man = json.loads((web / 'manifest.json').read_text())
ms = []
for e in man['meshes']:
    for nn, t in renames.get(e['name'], []):
        ms.append({**e, 'name': nn, 'tile': t})
man['meshes'] = ms
(web / 'manifest.json').write_text(json.dumps(man, indent=1))
print('SPACE_GLB_UDIM meshes', len(j['meshes']), '->', len(meshes), 'tiles', sorted({t for v in renames.values() for _, t in v}),
      'max match distance', f'{worst:.1e}', flush=True)
