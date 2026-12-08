"""Wind every connected part of a bake mesh toward its open side (root fix for black
back-faces, instead of baking both sides).

A bake shades the normal side only. Parts modelled inside-out (sofa cushions, kitchen
top, pillows) have their normal pointing into the furniture, so the visible side never
gets light. The old per-FACE test (furn_lm.orient_open_side: one ray along +/-normal)
was wrong on 86-97 % of the faces it turned. Here the decision is per PART (connected
faces, coincident vertices merged) and uses several rays per side on up to K faces:
  openness(side) = mean over rays of min(hit distance, REACH) / REACH  (miss = 1)
A part is flipped when its area-weighted back openness beats the front by MARGIN.
Parts open on both sides (sheets, curtains) or closed on both keep their winding.
"""
import time
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REACH = 20.0     # 2 m in 10 cm scene units: a cushion interior is up to ~0.8 m deep (30 cm read it as open)
K = 6            # sampled faces per part
MARGIN = 0.15    # back must be this much more open than the front
EPS = 0.002


def _components(n, e1, e2):
    """Union-find over n items, edges (e1, e2): hook the larger root onto the smaller,
    then pointer jumping until flat. O(log n) rounds instead of label propagation."""
    lab = np.arange(n, dtype=np.int32 if n < 2 ** 31 else np.int64)
    for _ in range(64):
        while True:                                   # flatten
            nl = lab[lab]
            if (nl == lab).all():
                break
            lab = nl
        la, lb = lab[e1], lab[e2]
        diff = la != lb
        if not diff.any():
            break
        lab[np.maximum(la[diff], lb[diff])] = np.minimum(la[diff], lb[diff])
    return lab


def parts(me, consistent=False):
    """Connected-part label per face; vertices at the same position count as one.
    consistent=True: faces join only across an edge they wind in opposite directions
    (a manifold edge with matching orientation), so an inside-out sub-shell glued to a
    correctly wound body (cushion on a sofa frame, split at sharp edges) is its own region."""
    nv, nf = len(me.vertices), len(me.polygons)
    co = np.empty(nv * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    q = np.round((co - co.min(0)) / 1e-4).astype(np.int64)          # 0.01 mm grid, < 2^20 per axis
    _, vid = np.unique((q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2], return_inverse=True)
    vid = vid.ravel()
    ls = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
    lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv)
    lv = vid[lv]
    if consistent:
        # Memory: one int64 key and one sort order per corner (60 M corners on a 20 M-face office are 480 MB
        # each); the rest is int32 and freed as soon as it is used. The old version held about ten such arrays
        # at once and passed the 18 GB memory limit after the orient probe. Same edges, same labels.
        del co, q
        nl = len(lv)
        lv = vid[lv].astype(np.int32)
        nvid = int(vid.max()) + 1
        del vid
        nxt = np.arange(1, nl + 1, dtype=np.int32)
        end = np.repeat(ls + lt, lt)
        wrap = nxt == end
        nxt[wrap] = np.repeat(ls, lt)[wrap]
        del end, wrap
        b = lv[nxt]
        del nxt
        fwd = lv < b                                   # corner direction along its edge
        key = np.minimum(lv, b).astype(np.int64) * nvid + np.maximum(lv, b)
        del lv, b
        o = np.argsort(key, kind='stable')
        key = key[o]
        same = key[1:] == key[:-1]
        del key
        # manifold edges: a run of exactly two corners (start s with s + 1 the same edge, s + 2 not)
        first = np.r_[True, ~same]
        two = np.flatnonzero(first[:-1] & same & np.r_[~same[1:], True])
        del same, first
        ds = fwd[o]
        del fwd
        ok = ds[two] != ds[two + 1]                    # wound in opposite directions = consistent
        del ds
        c1, c2 = o[two[ok]], o[two[ok] + 1]
        del o, two, ok
        # face of a corner: the last face starting at or before it
        e1 = (np.searchsorted(ls, c1, side='right') - 1).astype(np.int32)
        e2 = (np.searchsorted(ls, c2, side='right') - 1).astype(np.int32)
        del c1, c2
        lab = _components(nf, e1, e2)
        _, face_part = np.unique(lab, return_inverse=True)
        return face_part.ravel()
    lab = _components(vid.max() + 1, np.repeat(lv[ls], lt), lv)    # every loop vertex to its face's first
    _, face_part = np.unique(lab[lv[ls]], return_inverse=True)
    return face_part.ravel()


def scene_tree(obj, scene):
    verts, faces = [], []
    for o in [obj] + [o for o in scene.objects if o.type == 'MESH' and o is not obj and not o.hide_render
                      and not any(k in o.name for k in ('edge_filter', 'side-filter', 'Node'))]:
        me = o.data if o is obj else o.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
        m = np.array(o.matrix_world, np.float32)
        co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        base = len(verts)
        verts += [Vector(v) for v in co]
        faces += [[base + i for i in p.vertices] for p in me.polygons]
    return BVHTree.FromPolygons(verts, faces)


def decide(obj, scene, seed=0, consistent=True):
    t0 = time.perf_counter()
    me = obj.data
    nf = len(me.polygons)
    fp = parts(me, consistent)
    loose = parts(me, False) if consistent else fp     # enclosure is judged against the whole loose part
    t_parts = time.perf_counter() - t0
    tree = scene_tree(obj, scene)
    t_tree = time.perf_counter() - t0 - t_parts
    m = np.array(obj.matrix_world, np.float32)
    cen = np.empty(nf * 3, np.float32); me.polygons.foreach_get('center', cen)
    nrm = np.empty(nf * 3, np.float32); me.polygons.foreach_get('normal', nrm)
    area = np.empty(nf, np.float32); me.polygons.foreach_get('area', area)
    cen = cen.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    nrm = nrm.reshape(-1, 3) @ m[:3, :3].T
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    # up to K faces per part, drawn with probability ~ area (exponential race)
    rng = np.random.default_rng(seed)
    key = rng.exponential(size=nf) / np.maximum(area, 1e-12)
    order = np.lexsort((key, fp))
    fps = fp[order]
    start = np.r_[0, np.flatnonzero(np.diff(fps)) + 1]
    rank = np.arange(nf) - np.repeat(start, np.diff(np.r_[start, nf]))
    pick = order[rank < K]
    # 13 directions per side: the normal, 4 tilted 45 degrees, 8 tilted 70 degrees
    n = nrm[pick]
    t = np.cross(n, np.where(np.abs(n[:, 2:3]) < 0.9, [[0, 0, 1]], [[1, 0, 0]]))
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    b = np.cross(n, t)
    dirs = [n]
    for ang in (np.pi / 4, np.radians(70)):
        for v in (t, b, (t + b) / np.sqrt(2), (t - b) / np.sqrt(2)) if ang > 1 else (t, b):
            for s in (1, -1):
                dirs.append(n * np.cos(ang) + s * v * np.sin(ang))
    # Self-enclosure: a side inside its own closed part hits that same part in every
    # direction. Distance alone failed: inside a deep cushion (43 cm) read more open
    # than the 20 cm gap behind it.
    op = np.zeros((len(pick), 2), np.float32)
    part_of = loose[pick]
    rc = tree.ray_cast
    for side, sgn in ((0, 1.0), (1, -1.0)):
        for d in dirs:
            dd = d * sgn
            org = cen[pick] + dd * EPS
            acc = op[:, side]
            for i in range(len(pick)):
                hit = rc(Vector(org[i]), Vector(dd[i]), REACH)
                if hit[0] is not None and hit[2] < nf and loose[hit[2]] == part_of[i]:
                    acc[i] += 1.0
    op /= len(dirs)
    w = area[pick]
    npart = fp.max() + 1
    # op = self-enclosure share: high = this side is inside its own part
    front = np.bincount(fp[pick], w * op[:, 0], npart) / np.maximum(np.bincount(fp[pick], w, npart), 1e-12)
    back = np.bincount(fp[pick], w * op[:, 1], npart) / np.maximum(np.bincount(fp[pick], w, npart), 1e-12)
    flip_part = front > back + MARGIN
    info = {'faces': nf, 'parts': int(npart), 'rays': int(len(pick) * 10),
            'parts_flipped': int(flip_part.sum()), 'faces_flipped': int(flip_part[fp].sum()),
            'sec_parts': round(t_parts, 1), 'sec_tree': round(t_tree, 1),
            'sec_total': round(time.perf_counter() - t0, 1)}
    return flip_part[fp], info, front[fp], back[fp]


CORNER_FIELD = {'FLOAT': ('value', 1, np.float32), 'INT': ('value', 1, np.int32), 'INT8': ('value', 1, np.int8),
                'BOOLEAN': ('value', 1, bool), 'FLOAT2': ('vector', 2, np.float32), 'INT16_2D': ('value', 2, np.int16),
                'INT32_2D': ('value', 2, np.int32), 'FLOAT_VECTOR': ('vector', 3, np.float32),
                'FLOAT_COLOR': ('color', 4, np.float32), 'BYTE_COLOR': ('color', 4, np.float32),
                'QUATERNION': ('value', 4, np.float32)}


def reverse_faces(me, faces):
    """Reverse the winding of faces in place, as bmesh.ops.reverse_faces does, without a bmesh of the whole mesh
    (a 20 M-face office passed the 18 GB memory limit in bmesh). Corner k of a turned face takes old corner
    (n - k) % n (the first vertex stays first), its edge is the old edge of corner n - 1 - k, and every corner
    attribute (UV maps, custom normals, colours) moves with its corner."""
    faces = np.asarray(faces, np.int64)
    if not len(faces):
        return
    nf, nl = len(me.polygons), len(me.loops)
    ls = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
    cnt = lt[faces].astype(np.int64); s = ls[faces].astype(np.int64)
    k = np.arange(cnt.sum()) - np.repeat(np.r_[0, np.cumsum(cnt)[:-1]], cnt)
    base, n_ = np.repeat(s, cnt), np.repeat(cnt, cnt)
    dst = base + k                             # corners of the turned faces ...
    src = base + (n_ - k) % n_                 # ... and the corner each one takes
    esrc = base + n_ - 1 - k
    del k, base, n_

    def moved(buf, source):
        """buf with buf[dst] = old buf[source]; only the turned faces' corners are gathered (not the whole array)"""
        out = buf.copy()
        out[dst] = buf[source]
        return out

    cv = np.empty(nl, np.int32); me.loops.foreach_get('vertex_index', cv)
    me.loops.foreach_set('vertex_index', moved(cv, src)); del cv
    ce = np.empty(nl, np.int32); me.loops.foreach_get('edge_index', ce)
    me.loops.foreach_set('edge_index', moved(ce, esrc)); del ce, esrc
    for attr in list(me.attributes):
        if attr.domain != 'CORNER' or attr.name in ('.corner_vert', '.corner_edge'):
            continue
        if attr.data_type not in CORNER_FIELD:
            raise SystemExit(f'reverse_faces: corner attribute {attr.name} of type {attr.data_type}')
        field, width, dt = CORNER_FIELD[attr.data_type]
        buf = np.empty(nl * width, dt); attr.data.foreach_get(field, buf)
        attr.data.foreach_set(field, moved(buf.reshape(nl, width), src).ravel())
        del buf
    me.update()


def apply(obj, flip):
    """Reverse the winding of the flagged faces (UVs follow their loops)."""
    reverse_faces(obj.data, np.flatnonzero(flip))
