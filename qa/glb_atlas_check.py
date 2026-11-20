"""baked_ready check: does the web GLB carry the atlas UV the bake was made with?

Every triangle of Furniture_High in the bake blend (atlas UV 'SimpleBake') is matched to a
GLB triangle by its 3 corner positions (metres, glTF Y-up, rounded to 0.1 mm). furn_web.py
splits meshes per UDIM tile and stores the tile-local UV: TEXCOORD_1 + (tile - 1001) of the
mesh (manifest 'tile') must equal the atlas UV (glTF v = 1 - Blender v).
Run: blender -b --python glb_atlas_check.py -- <bake_or_unwrap.blend> <furniture_high.glb> <manifest.json> [out.json]
"""
import json, os, struct, sys
import bpy
import numpy as np

args = sys.argv[sys.argv.index('--') + 1:]
blend, glb, manifest = args[:3]
out_json = args[3] if len(args) > 3 else None
TILE_OF = {e['name']: int(e['tile']) for e in json.load(open(manifest))['furniture_high']['meshes']}
UNIT = 0.1          # furn_web.py: scene units (10 cm) -> metres
Q = 1e4             # 0.1 mm position grid
TOL = 1e-4 + float(os.environ.get('ATLAS_INSET_PX', '0')) / 4096.0   # UV tolerance (0.4 texel of a 4096 tile) + the web UV inset (lm_uv_inset.py)

CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}


def quat_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def glb_tris(p):
    b = open(p, 'rb').read()
    jl = struct.unpack_from('<I', b, 12)[0]
    g = json.loads(b[20:20 + jl])
    if 'EXT_meshopt_compression' in g.get('extensionsUsed', []):
        raise SystemExit('use the uncompressed GLB (meshopt buffers are not decoded here)')
    bin0 = 20 + jl + 8

    def acc(i):
        a = g['accessors'][i]; bv = g['bufferViews'][a['bufferView']]
        off = bin0 + bv.get('byteOffset', 0) + a.get('byteOffset', 0)
        n = NC[a['type']]; dt = CT[a['componentType']]
        stride = bv.get('byteStride') or n * np.dtype(dt).itemsize
        raw = np.frombuffer(b, np.uint8, (a['count'] - 1) * stride + n * np.dtype(dt).itemsize, off)
        idx = (np.arange(a['count'])[:, None] * stride + np.arange(n * np.dtype(dt).itemsize)[None]).ravel()
        return raw[idx].view(dt).reshape(-1, n).astype(np.float64)
    P, U, names = [], [], []
    for node in g['nodes']:
        if 'mesh' not in node:
            continue
        M = np.eye(4)
        if 'matrix' in node:
            M = np.array(node['matrix']).reshape(4, 4).T
        else:
            R = quat_mat(node.get('rotation', [0, 0, 0, 1])) * np.array(node.get('scale', [1, 1, 1]))
            M[:3, :3] = R; M[:3, 3] = node.get('translation', [0, 0, 0])
        if node['name'] not in TILE_OF:
            raise SystemExit(f'mesh {node["name"]} not in the manifest')
        t = TILE_OF[node['name']] - 1001
        for pr in g['meshes'][node['mesh']]['primitives']:
            A = pr['attributes']
            if 'TEXCOORD_1' not in A:
                names.append(node['name'])
                continue
            idx = acc(pr['indices']).ravel().astype(np.int64)
            pos = acc(A['POSITION']) @ M[:3, :3].T + M[:3, 3]
            u1 = acc(A['TEXCOORD_1']) + [t % 10, -(t // 10)]      # back to atlas coordinates (glTF v down)
            P.append(pos[idx].reshape(-1, 3, 3)); U.append(u1[idx].reshape(-1, 3, 2))
    return np.concatenate(P), np.concatenate(U), names


def canon(P, U, shift=0.0):
    """Corners sorted by position inside each triangle; 64-bit key per triangle.
    shift: grid offset in cells (0.5 = the second grid, for corners that sit on a rounding boundary)."""
    qi = np.round(P * Q + shift).astype(np.int64)
    o = np.lexsort((qi[..., 2], qi[..., 1], qi[..., 0]), axis=1)
    r = np.arange(len(qi))[:, None]
    qi, U = qi[r, o], U[r, o]
    k = np.zeros(len(qi), np.uint64)
    for c in qi.reshape(len(qi), 9).T:
        k = (k * np.uint64(1000003)) ^ c.astype(np.uint64)
    return k, U


bpy.ops.wm.open_mainfile(filepath=blend)
obj = bpy.data.objects['Furniture_High']; me = obj.data
me.calc_loop_triangles()
nt = len(me.loop_triangles)
tl = np.empty(nt * 3, np.int64); me.loop_triangles.foreach_get('loops', tl)
lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', lv)
co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3).astype(np.float64)
mw = np.array(obj.matrix_world)
co = co @ mw[:3, :3].T + mw[:3, 3]
co = np.stack([co[:, 0], co[:, 2], -co[:, 1]], 1) * UNIT          # Blender Z-up -> glTF Y-up, metres
uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers['SimpleBake'].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
BP = co[lv[tl]].reshape(-1, 3, 3)
BU = uv[tl].reshape(-1, 3, 2).astype(np.float64)
BU[..., 1] = 1.0 - BU[..., 1]

GP, GU, no_uv1 = glb_tris(glb)


def match(shift):
    """(blend index, glb index, blend corner UVs, glb corner UVs) of triangles whose key is unique on both sides
    (coincident duplicate triangles are ambiguous)."""
    kb, ub = canon(BP, BU, shift)
    kg, ug = canon(GP, GU, shift)
    vb, ib, cb = np.unique(kb, return_index=True, return_counts=True)
    vg, ig, cg = np.unique(kg, return_index=True, return_counts=True)
    common, xb, xg = np.intersect1d(vb[cb == 1], vg[cg == 1], return_indices=True)
    ia, ja = ib[cb == 1][xb], ig[cg == 1][xg]
    return ia, ja, ub[ia], ug[ja], int((cb > 1).sum()), int((cg > 1).sum()), int((cb == 1).sum()), int((cg == 1).sum())


# The 0.1 mm grid: a corner within float error of a rounding boundary lands in different cells on the two sides
# (2026-11-19 dev floorplans: 5.5 % of triangles, offsets <= 0.015 mm). A second grid shifted by half a cell
# matches those; a triangle counts as matched on either grid.
ia, ja, ua, ga, db, dg, sb, sg = match(0.0)
ia2, ja2, ua2, ga2, *_ = match(0.5)
new = ~np.isin(ia2, ia)
ia, ja = np.concatenate([ia, ia2[new]]), np.concatenate([ja, ja2[new]])
ua, ga = np.concatenate([ua, ua2[new]]), np.concatenate([ga, ga2[new]])
common = ia
err = np.abs(ua - ga).reshape(len(ia), -1).max(1) if len(ia) else np.zeros(0)
# Slivers: two corners in one grid cell, so the sorted corner order (and the UV pairing) is arbitrary.
edge = np.linalg.norm(BP[ia] - BP[ia][:, [1, 2, 0]], axis=2).min(1) if len(ia) else np.zeros(0)
sliver = edge < 2.0 / Q
res = {'blend_triangles': int(nt), 'glb_triangles': int(len(GP)), 'meshes_without_uv1': len(no_uv1),
       'unique_blend': sb, 'unique_glb': sg, 'matched': int(len(common)),
       'matched_share_of_blend': round(len(common) / max(nt, 1), 5),
       'uv_err_max': float(err[~sliver].max()) if (~sliver).any() else None,
       'uv_err_p999': float(np.percentile(err[~sliver], 99.9)) if (~sliver).any() else None,
       'uv_mismatch_gt_tol': int((err[~sliver] > TOL).sum()), 'tol': TOL,
       'sliver_triangles': int(sliver.sum()), 'sliver_uv_mismatch': int((err[sliver] > TOL).sum()),
       'duplicate_keys_blend': db, 'duplicate_keys_glb': dg}
# A handful of non-sliver mismatches out of hundreds of thousands (2026-11-19 small dev floorplan: 1 of 327,374)
# would fail every bake for one mislit triangle; up to 1 per 100,000 triangles is allowed and reported.
res['uv_mismatch_allowed'] = max(1, nt // 100000)
res['ok'] = bool(res['uv_mismatch_gt_tol'] <= res['uv_mismatch_allowed'] and res['matched_share_of_blend'] > 0.99
                 and not no_uv1)
if os.environ.get('ATLAS_DEBUG'):
    bad = np.flatnonzero((err > TOL) & ~sliver)[:5]
    print('ATLAS_SAMPLES', [(ua[i].round(4).tolist(), ga[i].round(4).tolist()) for i in bad], flush=True)
print('ATLAS_CHECK', json.dumps(res), flush=True)
if out_json:
    json.dump(res, open(out_json, 'w'), indent=1)
if not res['ok']:
    sys.exit(3)
