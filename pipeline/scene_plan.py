"""CAD-style floor plan of the baked scene (web/plan.svg): walls cut at 1 m, doors / windows, furniture
outlines, room names with area and size, overall dimensions.

Run: blender -b <render-engine scene .blend> --python scene_plan.py -- <web_dir> [title]
Reads the same render-engine scene as the bake, so the plan matches the 3D exactly:
  walls      every mesh under 'structures' / 'construction' (not floor_ / roof_) cut by the plane 1 m above
             the floor. The cut pieces are chained into closed outlines and filled black; door openings are
             gaps because nothing is there at 1 m.
  rooms      floor_<roomId> meshes (idprop 'room': label, height): outline, name, area (m2), width x depth (mm)
  furniture  the products under 'items' and every collection instance, as the convex outline seen from above.
             Ceiling lights (bottom above 1.8 m) are left out.
  doors      swing doors (editorType 51): frame, open leaf and quarter-circle swing on the hinge side the
             planner shows (handle / push signs are in the object scale); windows: frame and glass lines.
SVG units are millimetres (1 unit = 1 mm, y down = viewer -Z), so the file opens at true scale in CAD tools.
A failure here never fails the bake: the viewer simply has no 도면 tab.
"""
import html
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

ARGS = sys.argv[sys.argv.index('--') + 1:]
WEB = Path(ARGS[0])
TITLE = ARGS[1] if len(ARGS) > 1 else ''
# scene units -> mm. The render engine places the planner's millimetre glTF under 'Anchor' scaled 0.015, so one
# scene unit is 1 / 0.015 = 66.7 mm. The old fixed 100 (0.1 m units) drew X9nDHZ04EEAD945E3324912 1.5 x too large:
# 13,860 mm and 100 m2 where the planner shows 9,240 mm and 44.5 m2 (2026-11-26).
_anchor = bpy.data.objects.get('Anchor')
_anchor_scale = abs(_anchor.matrix_world.to_scale()[0]) if _anchor else 0.0
MM = 1.0 / _anchor_scale if _anchor_scale > 1e-6 else 100.0
CUT_M = 1.0                   # section height above the floor
CEILING_ITEM_M = 1.8          # products starting above this are ceiling lights / upper decor: not drawn
SNAP = 2.0                    # mm: endpoints closer than this are the same point when chaining the cut
OPENING = {'door', 'window', 'curtain', 'blind'}


def prop(o, key, default=''):
    try:
        v = o[key]
    except (KeyError, TypeError):
        return default
    return v if isinstance(v, (str, int, float)) else default


def plan(x, y):
    """scene XY -> plan mm (x right, y down)."""
    return (x * MM, -y * MM)


def world_mesh(o, depsgraph):
    """World-space vertices and triangles of an object, modifiers applied."""
    ev = o.evaluated_get(depsgraph)
    me = ev.to_mesh()
    try:
        me.calc_loop_triangles()
        n = len(me.vertices)
        co = np.empty(n * 3, np.float64)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        tri = np.empty(len(me.loop_triangles) * 3, np.int64)
        me.loop_triangles.foreach_get('vertices', tri)
    finally:
        ev.to_mesh_clear()
    m = np.array(o.matrix_world, np.float64)
    co = co @ m[:3, :3].T + m[:3, 3]
    return co, tri.reshape(-1, 3)


def cut_segments(co, tri, z):
    """Segments where the triangles cross the plane height z (scene units)."""
    if not len(tri):
        return []
    d = co[:, 2] - z
    t = tri[(np.min(d[tri], 1) < 0) & (np.max(d[tri], 1) > 0)]
    segs = []
    for a, b, c in t:
        pts = []
        for i, j in ((a, b), (b, c), (c, a)):
            if (d[i] < 0) != (d[j] < 0):
                s = d[i] / (d[i] - d[j])
                p = co[i] + (co[j] - co[i]) * s
                pts.append(plan(p[0], p[1]))
        if len(pts) == 2 and math.dist(*pts) > 0.5:
            segs.append(pts)
    return segs


def chain(segs):
    """Join segments into polylines by shared endpoints; returns (closed loops, open lines)."""
    key = lambda p: (round(p[0] / SNAP), round(p[1] / SNAP))
    ends = {}
    for i, (p, q) in enumerate(segs):
        ends.setdefault(key(p), []).append((i, 0))
        ends.setdefault(key(q), []).append((i, 1))
    used = [False] * len(segs)
    loops, lines = [], []
    for start in range(len(segs)):
        if used[start]:
            continue
        used[start] = True
        line = [segs[start][0], segs[start][1]]
        for grow_front in (False, True):
            while True:
                tip = line[0] if grow_front else line[-1]
                nxt = next(((i, e) for i, e in ends.get(key(tip), ()) if not used[i]), None)
                if nxt is None:
                    break
                i, e = nxt
                used[i] = True
                p = segs[i][1 - e]
                if grow_front:
                    line.insert(0, p)
                else:
                    line.append(p)
        if len(line) > 3 and key(line[0]) == key(line[-1]):
            loops.append(line[:-1])
        else:
            lines.append(line)
    return loops, lines


def hull(pts):
    """Convex hull (monotone chain) of 2D points."""
    pts = sorted(set(pts))
    if len(pts) < 3:
        return pts
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0:
            hi.pop()
        hi.append(p)
    return lo[:-1] + hi[:-1]


def area_mm2(poly):
    return abs(sum(poly[i][0] * poly[i - 1][1] - poly[i - 1][0] * poly[i][1] for i in range(len(poly)))) / 2


def corner_gaps(polys, snap=6.0, min_area=1000.0, max_area=40000.0):
    """Triangles that no piece covers where wall pieces meet at a corner.

    Each wall's top outline is mitred on its own, so three pieces meeting at a corner can leave a triangle
    between them (a white triangle at wall corners and joints of the plan, dev YZxmDAU47F285EC91564B68: 13
    of them, always 100 x 200 mm). Such a triangle has all three corners on piece corners (within `snap` mm), all
    three sides on piece sides, and nothing of any piece inside it; it is returned so it can be filled.
    """
    pts = []

    def vid(p):
        for i, q in enumerate(pts):
            if abs(p[0] - q[0]) <= snap and abs(p[1] - q[1]) <= snap:
                return i
        pts.append(p)
        return len(pts) - 1

    adj = {}
    for poly in polys:
        ids = [vid(p) for p in poly]
        for i in range(len(ids)):
            a, b = ids[i - 1], ids[i]
            if a != b:
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)
    boxes = [(min(x for x, _ in q), min(y for _, y in q), max(x for x, _ in q), max(y for _, y in q)) for q in polys]

    def covered(pt):
        x, y = pt
        for (x0, y0, x1, y1), q in zip(boxes, polys):
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            inside = False
            for i in range(len(q)):
                (ax, ay), (bx, by) = q[i - 1], q[i]
                if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
                    inside = not inside
            if inside:
                return True
        return False

    out = []
    for a in adj:
        for b in adj[a]:
            if b <= a:
                continue
            for c in adj[a] & adj[b]:
                if c <= b:
                    continue
                A, B, C = pts[a], pts[b], pts[c]
                area = abs((B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1])) / 2
                if not min_area <= area <= max_area:
                    continue
                probes = [((A[0] + B[0] + C[0]) / 3, (A[1] + B[1] + C[1]) / 3)]
                for P, Q, R in ((A, B, C), (B, A, C), (C, A, B)):
                    probes.append(((P[0] * 2 + Q[0] + R[0]) / 4, (P[1] * 2 + Q[1] + R[1]) / 4))
                if not any(covered(q) for q in probes):
                    out.append([A, B, C])
    return out


def floor_outline(o):
    """Outer boundary of a floor mesh in plan mm (largest boundary loop)."""
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.transform(o.matrix_world)
    edges = [e for e in bm.edges if e.is_boundary]
    segs = [[plan(e.verts[0].co.x, e.verts[0].co.y), plan(e.verts[1].co.x, e.verts[1].co.y)] for e in edges]
    z = min((v.co.z for v in bm.verts), default=0.0)
    bm.free()
    loops, _ = chain(segs)
    return (max(loops, key=area_mm2) if loops else None), z


def path(poly, close=True):
    return 'M' + ' L'.join(f'{x:.0f},{y:.0f}' for x, y in poly) + (' Z' if close else '')


def fmt(mm):
    return f'{int(round(mm)):,}'


depsgraph = bpy.context.evaluated_depsgraph_get()

# ---------------------------------------------------------------- rooms
rooms, floor_z = [], []
for o in bpy.data.objects:
    if o.type != 'MESH' or not o.name.startswith('floor_') or 'room' not in o.keys():
        continue
    poly, z = floor_outline(o)
    if not poly or area_mm2(poly) < 0.5e6:
        continue
    r = o['room']
    rooms.append({'id': prop(r, 'archiId', o.name[6:]), 'label': prop(r, 'label'), 'poly': poly})
    floor_z.append(z)
if not floor_z:
    raise SystemExit('scene_plan: no floor_ rooms in the scene')
z0 = float(np.median(floor_z))
cut_z = z0 + CUT_M * 1000 / MM

# names from the room tour (scene_info.json, written just before) where the editor has no label
try:
    scene_info = json.loads((WEB / 'scene_info.json').read_text())
    tour = {r['id']: r['name'] for r in scene_info['rooms']}
    room_for_placement = {str(item['placement']): r['name'] for r in scene_info['rooms']
                          for item in r.get('pieces', []) if item.get('placement')}
except (OSError, ValueError, KeyError):
    tour, room_for_placement = {}, {}

# ---------------------------------------------------------------- walls (section at 1 m)
# The render engine builds a wall from loose faces: edge_<wallId>_<side> (the two sides, idprop 'wall') and
# wall-ceiling-<wallId> (the top). There are no faces at the door jambs, so the 1 m cut of the sides never closes.
# The wall is drawn as its top outline (true thickness, mitred corners), kept only along the stretches where its
# sides exist at 1 m: doors and openings become gaps.
def clip(poly, n, c):
    """Part of the polygon where dot(p, n) >= c (Sutherland-Hodgman, one half-plane)."""
    out = []
    for i in range(len(poly)):
        a, b = poly[i - 1], poly[i]
        da, db = a[0] * n[0] + a[1] * n[1] - c, b[0] * n[0] + b[1] * n[1] - c
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            t = da / (da - db)
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def merge(spans, gap=30):
    spans = sorted(spans)
    out = []
    for a, b in spans:
        if out and a <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


wall_sides, caps, other = {}, {}, []
elevation_parts = []
structures = bpy.data.objects.get('structures')
for o in (structures.children_recursive if structures else []):
    if o.type != 'MESH' or o.hide_render or o.name.startswith(('floor_', 'roof_')):
        continue
    co, tri = world_mesh(o, depsgraph)
    elevation_parts.append((co, tri))
    wall = o.get('wall') if o.name.startswith('edge_') else None
    if o.name.startswith('wall-ceiling-'):
        caps[o.name[len('wall-ceiling-'):]] = co
    elif wall is not None and prop(wall, 'archiId'):
        wall_sides.setdefault(prop(wall, 'archiId'), []).extend(cut_segments(co, tri, cut_z))
    else:
        other += cut_segments(co, tri, cut_z)

walls = []
for wid, co in caps.items():
    poly = hull([plan(x, y) for x, y in np.round(co[:, :2], 3)])   # the top of a straight wall is convex
    segs = wall_sides.get(wid, [])
    if len(poly) < 3 or not segs:
        continue                                                      # no side at 1 m: a full-width opening
    # wall axis: the longest edge of the top outline
    i = max(range(len(poly)), key=lambda i: math.dist(poly[i - 1], poly[i]))
    (ax, ay), (bx, by) = poly[i - 1], poly[i]
    L = math.dist((ax, ay), (bx, by))
    u = ((bx - ax) / L, (by - ay) / L)
    spans = merge([sorted((p[0] * u[0] + p[1] * u[1], q[0] * u[0] + q[1] * u[1])) for p, q in segs])
    lo = min(p[0] * u[0] + p[1] * u[1] for p in poly)
    hi = max(p[0] * u[0] + p[1] * u[1] for p in poly)
    for a, b in spans:
        # the run reaches the wall end: keep the mitred corner of the top outline
        a = lo - 1 if a - lo < 60 else a
        b = hi + 1 if hi - b < 60 else b
        piece = clip(clip(poly, u, a), (-u[0], -u[1]), -b)
        if len(piece) >= 3 and area_mm2(piece) > 100:
            walls.append(piece)
# columns and anything else under structures / construction: the plain 1 m cut
construction = bpy.data.objects.get('construction')
cols, boxes = list(other), []
for o in (construction.children_recursive if construction else []):
    if o.type != 'MESH' or o.hide_render:
        continue
    co, tri = world_mesh(o, depsgraph)
    elevation_parts.append((co, tri))
    (cols if 'column' in o.name else boxes).extend(cut_segments(co, tri, cut_z))
loops, open_lines = chain(cols)                  # columns: black like the walls
c_loops, c_lines = chain(boxes)                  # counters, boxes: grey
blocks = []

# ---------------------------------------------------------------- furniture / doors / windows (top view)
# Each product is drawn as a CAD block: its real top view, rastered from the mesh as a height map (highest point
# per cell). The silhouette is the outline; steps in height are the inner lines (seat / back / arms of a chair,
# pillows on a mattress, a monitor on a desk), so the drawing shows what the product is, not just its hull.
# A block is made once per product and placed with <use>: the 105 desks of an office cost one drawing.
# Block coordinates: mm, x right, y down (as the plan), z up, in the product's own frame (scale applied, rotation not).
JUMP_MM = 35.0                # a height step larger than this inside the product is drawn as a line


def sample(co, limit=4000):
    return co if len(co) <= limit else co[np.linspace(0, len(co) - 1, limit).astype(int)]


def surface_grid(co, tri, cell, ox, oy, nx, ny):
    """Scan triangle spans at cell centres, keeping the nearest surface depth."""
    H = np.full((ny, nx), -np.inf)
    if not len(tri):
        return H
    # Bound temporary arrays even for very large products.
    for start in range(0, len(tri), 8192):
        p = co[tri[start:start + 8192]]
        q = np.roll(p, -1, axis=1)
        bottom, top = p[:, :, 1].min(1), p[:, :, 1].max(1)
        for row in range(max(0, math.ceil((bottom.min() - oy) / cell - .5)),
                         min(ny, math.ceil((top.max() - oy) / cell - .5))):
            y = oy + (row + .5) * cell
            active = (bottom <= y) & (y < top)
            if not active.any():
                continue
            u, v = p[active], q[active]
            hit = (u[:, :, 1] > y) != (v[:, :, 1] > y)
            t = np.divide(y - u[:, :, 1], v[:, :, 1] - u[:, :, 1],
                          out=np.zeros_like(u[:, :, 1]), where=hit)
            x = u[:, :, 0] + t * (v[:, :, 0] - u[:, :, 0])
            z = u[:, :, 2] + t * (v[:, :, 2] - u[:, :, 2])
            i = np.arange(len(u))
            left = np.where(hit, x, np.inf).argmin(1)
            right = np.where(hit, x, -np.inf).argmax(1)
            lo, hi = x[i, left], x[i, right]
            first = np.ceil((lo - ox) / cell - .5).astype(int)
            last = np.floor((hi - ox) / cell - .5).astype(int)
            slope = np.divide(z[i, right] - z[i, left], hi - lo,
                              out=np.zeros_like(lo), where=hi > lo)
            for offset in range(max(0, int((last - first).max()) + 1)):
                col = first + offset
                mask = col <= last
                c = col[mask]
                depth = z[i[mask], left[mask]] + (ox + (c + .5) * cell - lo[mask]) * slope[mask]
                np.maximum.at(H[row], c, depth)
    return H


def simplify(line, tol, closed=False):
    """Douglas-Peucker: the cell staircase of a slanted or round edge becomes straight segments."""
    p = np.asarray(line, np.float64)
    if closed:
        p = np.vstack([p, p[:1]])
    if len(p) < 3:
        return p.tolist()
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    stack = [(0, len(p) - 1)]
    while stack:
        s, e = stack.pop()
        if e <= s + 1:
            continue
        d, seg = p[e] - p[s], p[s + 1:e] - p[s]
        L = math.hypot(*d)
        dist = np.abs(seg[:, 0] * d[1] - seg[:, 1] * d[0]) / L if L > 1e-9 else np.hypot(seg[:, 0], seg[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep[s + 1 + k] = True
            stack += [(s, s + 1 + k), (s + 1 + k, e)]
    q = p[keep]
    return (q[:-1] if closed else q).tolist()


def trace_loops(occ):
    """Closed outlines of the occupied cells, in grid corner coordinates (x = column, y = row).
    Boundary edges run clockwise with the cells on the right; at a corner shared by two diagonal cells the
    trace turns right, so every loop closes (a plain endpoint chain breaks there and loses the outline)."""
    out = {}
    pad = np.pad(occ, 1)
    c = pad[1:-1, 1:-1]
    for (dy, dx), (p, q) in (((-1, 0), ((0, 0), (1, 0))), ((0, 1), ((1, 0), (1, 1))),
                             ((1, 0), ((1, 1), (0, 1))), ((0, -1), ((0, 1), (0, 0)))):
        nb = pad[1 + dy:pad.shape[0] - 1 + dy, 1 + dx:pad.shape[1] - 1 + dx]
        i, j = np.nonzero(c & ~nb)
        for i0, j0 in zip(i.tolist(), j.tolist()):
            out.setdefault((j0 + p[0], i0 + p[1]), []).append((j0 + q[0], i0 + q[1]))
    loops = []
    while out:
        start = next(iter(out))
        loop, cur, d = [start], start, None
        while True:
            nxt = out.get(cur)
            if not nxt:
                break
            if len(nxt) > 1 and d is not None:
                right = (-d[1], d[0])
                nxt.sort(key=lambda v: 0 if (v[0] - cur[0], v[1] - cur[1]) == right else 1)
            v = nxt.pop(0)
            if not nxt:
                del out[cur]
            d = (v[0] - cur[0], v[1] - cur[1])
            cur = v
            if cur == start:
                break
            loop.append(cur)
        loops.append(loop)
    return loops


def make_block(co, tri):
    lo, hi = co.min(0), co.max(0)
    size = hi - lo
    cell = max(float(max(size[0], size[1])) / 220, 2.5)       # ≈ 220 cells on the long side
    nx, ny = int(size[0] // cell) + 3, int(size[1] // cell) + 3
    ox, oy = lo[0] - cell, lo[1] - cell
    H = surface_grid(co, tri, cell, ox, oy, nx, ny)
    occ = np.isfinite(H)
    Hz = np.where(occ, H, 0.0)
    inner = []
    # height steps on the cell borders: between columns (vertical segments) and between rows (horizontal segments)
    for a, b, ha, hb, vertical in ((occ[:, :-1], occ[:, 1:], Hz[:, :-1], Hz[:, 1:], True),
                                   (occ[:-1], occ[1:], Hz[:-1], Hz[1:], False)):
        i, j = np.nonzero(a & b & (np.abs(ha - hb) > JUMP_MM))
        for i0, j0 in zip(i.tolist(), j.tolist()):
            if vertical:
                x = ox + (j0 + 1) * cell
                inner.append([(x, oy + i0 * cell), (x, oy + (i0 + 1) * cell)])
            else:
                y = oy + (i0 + 1) * cell
                inner.append([(ox + j0 * cell, y), (ox + (j0 + 1) * cell, y)])
    loops = [[(ox + x * cell, oy + y * cell) for x, y in l] for l in trace_loops(occ)]
    loops = [q for q in (simplify(l, cell * 1.15, True) for l in loops) if len(q) >= 3 and area_mm2(q) > cell * cell * 4]
    i_loops, i_lines = chain(inner)
    lines = [simplify(l + l[:1], cell * 1.15) for l in i_loops] + [simplify(l, cell * 1.15) for l in i_lines]
    lines = [q for q in lines if sum(math.dist(q[k - 1], q[k]) for k in range(1, len(q))) > cell * 3]
    return {'loops': loops, 'lines': lines, 'w': float(size[0]), 'd': float(size[1]),
            'xmin': float(lo[0]), 'ymin': float(lo[1]), 'zmin': float(lo[2]), 'zmax': float(hi[2]),
            'hull': hull([tuple(p) for p in np.round(sample(co)[:, :2], 1).tolist()])}


def frame(M):
    """Turn about the world up axis only (the product frame itself may be tilted: GLB imports are Y-up).
    Returns the turn, the block key part (scale, mirror) and the SVG matrix block -> plan mm."""
    A = M[:3, :3]
    ax = next((A[:, i] for i in range(3) if math.hypot(A[0, i], A[1, i]) > 0.5 * np.linalg.norm(A[:, i])), A[:, 0])
    t = math.atan2(ax[1], ax[0])
    c, s = math.cos(t), math.sin(t)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    shape = rz.T @ A                                    # what is left after the turn: scale, tilt, mirror
    key = tuple(np.round(shape, 3).ravel())
    return rz, key, (c, -s, s, c, MM * M[0, 3], -MM * M[1, 3])


def to_block(local, M, rz):
    """Product-frame points -> block mm: world size and orientation, without the turn and the position."""
    L = (local @ (rz.T @ M[:3, :3]).T) * MM
    L[:, 1] *= -1
    return L


def xf_apply(xf, pts):
    a, b, c, d, e, f = xf
    return [(a * x + c * y + e, b * x + d * y + f) for x, y in pts]


blocks_by_key, shapes = {}, []
block_geometry = {}


def place(cls, name, placement, M, key, local_geometry, product=''):
    spec = key
    rz, shape, xf = frame(M)
    key = (key, shape)
    if key not in blocks_by_key:
        co, tri = local_geometry()
        if not len(co):
            return
        coords = to_block(co, M, rz)
        blk = blocks_by_key[key] = make_block(coords, tri)
        if cls not in OPENING:
            blk['views'] = []
            for axis, depth, sign in ((0, 1, 1), (1, 0, 1)):
                view = make_block(np.column_stack((coords[:, axis], -coords[:, 2], sign * coords[:, depth])), tri)
                blk['views'].append(view)
        blk['id'] = f'b{len(blocks_by_key)}'
        if cls not in OPENING:
            block_geometry[blk['id']] = (coords, tri)
    blk = blocks_by_key[key]
    if blk['zmin'] / MM + M[2, 3] - z0 > CEILING_ITEM_M * 1000 / MM:
        return                                         # ceiling lights, upper decor
    if blk['zmax'] - blk['zmin'] < 50 and blk['w'] * blk['d'] > 20e6:
        return                                         # a floor finish placed as a product (an office's 바닥재)
    poly = hull(xf_apply(xf, blk['hull']))
    if len(poly) >= 3 and area_mm2(poly) > 2500:       # skip specks under 5 x 5 cm
        shapes.append({'kind': 'opening' if cls in OPENING else 'furniture', 'name': name, 'poly': poly,
                       'xf': xf, 'block': blk, 'placement': placement, 'spec': spec, 'product': product,
                       'room': room_for_placement.get(str(placement), ''), 'z': M[2, 3] * MM,
                       'top': blk['zmax'] / MM + M[2, 3]})


def gather(meshes, to_local=None):
    cos, tris, n = [], [], 0
    for m in meshes:
        co, tri = world_mesh(m, depsgraph)
        if to_local is not None:
            co = co @ to_local[:3, :3].T + to_local[:3, 3]
        cos.append(co)
        tris.append(tri + n)
        n += len(co)
    return (np.concatenate(cos), np.concatenate(tris)) if cos else (np.zeros((0, 3)), np.zeros((0, 3), np.int64))


def material_signature(meshes):
    return tuple(sorted({slot.material.name for obj in meshes
                         for slot in obj.material_slots if slot.material}))


SWING_DOOR = 51                       # editorType.code of the planner's swing door (render-package-fast swing_door.py)
# The planner draws a swing door in its own frame: centre at the origin, x along the wall, hinge on the
# +x end, opening towards +depth (packages/player SwingDoor2.tsx). The render engine imports the product
# glTF (Y-up: planner depth +z -> Blender local -y) and multiplies the handle / push signs into the object
# scale, so the same canonical drawing in the object frame lands on the right side by itself.
DOOR_DEPTH_SIGN = -1.0
symbols, openings = [], []


def record_opening(kind, name, M, co, tri):
    if not len(co):
        return
    elevation_parts.append((co, tri))
    rz, _, _ = frame(M)
    size = np.ptp((co - M[:3, 3]) @ rz, axis=0) * MM
    lo, hi = co.min(0) * MM, co.max(0) * MM
    code = 'D' if kind == 'door' else 'W'
    i = sum(item['kind'] == kind for item in openings) + 1
    openings.append({'id': f'{code}{i:02}', 'kind': kind, 'name': name, 'lo': lo, 'hi': hi,
                     'width': round(max(size[:2])), 'height': round(size[2]), 'base': round(lo[2] - z0 * MM)})


def opening_symbol(cls, top, meshes, M):
    """Door swing (arc + open leaf) or window (frame + glass lines) in plan mm, or None."""
    co, _ = gather(meshes, np.linalg.inv(M))
    if len(co) < 4:
        return None
    lo, hi = co.min(0), co.max(0)
    up = int(np.argmax([abs(M[2, i]) / max(np.linalg.norm(M[:3, i]), 1e-12) for i in range(3)]))
    flat = [i for i in range(3) if i != up]
    ext = hi - lo
    wall, depth = (flat[0], flat[1]) if ext[flat[0]] >= ext[flat[1]] else (flat[1], flat[0])
    c = (lo + hi) / 2
    c[up] = lo[up]

    def at(u, v):                                 # wall / depth offsets (local units) -> plan mm
        q = c.copy()
        q[wall] += u
        q[depth] += v
        w = M @ np.append(q, 1.0)
        return plan(w[0], w[1])

    hw, hd = ext[wall] / 2, ext[depth] / 2
    if cls == 'door' and int(prop(top, 'editorTypeCode', 0) or 0) == SWING_DOOR:
        r = ext[wall]
        hinge, closed, opened = at(hw, 0), at(-hw, 0), at(hw, DOOR_DEPTH_SIGN * r)
        rad = math.dist(hinge, closed)
        cross = (closed[0] - hinge[0]) * (opened[1] - hinge[1]) - (closed[1] - hinge[1]) * (opened[0] - hinge[0])
        return {'kind': 'door', 'frame': [at(-hw, -hd), at(hw, -hd), at(hw, hd), at(-hw, hd)],
                'leaf': [hinge, opened], 'arc': (closed, opened, rad, 1 if cross > 0 else 0)}
    if cls == 'window':
        return {'kind': 'window', 'frame': [at(-hw, -hd), at(hw, -hd), at(hw, hd), at(-hw, hd)],
                'lines': [[at(-hw, v), at(hw, v)] for v in (-hd / 3, hd / 3)]}
    return None


items = bpy.data.objects.get('items')
for top in (items.children if items else []):
    meshes = [c for c in [top, *top.children_recursive] if c.type == 'MESH' and not c.hide_render]
    if not meshes:
        continue
    M = np.array(top.matrix_world, np.float64)
    name = prop(top, 'productName') or prop(top, 'categoryLabelKo')
    cls = str(prop(top, 'semanticClass')).lower()
    if cls in ('door', 'window'):
        known = len(openings)
        record_opening(cls, name, M, *gather(meshes))
        sym = opening_symbol(cls, top, meshes, M)
        if sym is not None:
            sym['name'] = name
            sym['id'] = openings[-1]['id'] if len(openings) > known else ''
            symbols.append(sym)
            continue
    place(cls, name, top.name, M, ('item', prop(top, 'id') or name.strip(), cls, material_signature(meshes)),
          lambda meshes=meshes, M=M: gather(meshes, np.linalg.inv(M)), prop(top, 'id'))
for inst in bpy.context.scene.objects:
    if inst.instance_type != 'COLLECTION' or not inst.instance_collection or inst.hide_render:
        continue
    col = inst.instance_collection
    meshes = [o for o in col.all_objects if o.type == 'MESH']
    if not meshes:
        continue
    # the instancer carries the product props itself; fall back to the source objects
    src = inst if (prop(inst, 'semanticClass') or prop(inst, 'productName')) else next(
        (o for o in col.all_objects if prop(o, 'semanticClass') or prop(o, 'productName')), None)
    M = np.array(inst.matrix_world @ Matrix.Translation(-col.instance_offset), np.float64)
    # o.matrix_world of a collection object is its place inside the collection: already the product frame
    cls = str(prop(src, 'semanticClass')).lower() if src else ''
    name = (prop(src, 'productName') or prop(src, 'categoryLabelKo')) if src else ''
    if cls in ('door', 'window'):
        local, triangles = gather(meshes)
        record_opening(cls, name, M, local @ M[:3, :3].T + M[:3, 3], triangles)
    placement = inst.name
    product = (prop(src, 'id') if src else '') or col.name
    place(cls, name, placement, M, ('col', product, cls, material_signature(meshes)), lambda meshes=meshes: gather(meshes),
          prop(src, 'id') if src else '')

# One number per product name and size, shown on the plan and in the furniture schedule.
# drawn low to high: a rug first, the armchair standing on it over the rug
furn = sorted((sh for sh in shapes if sh['kind'] == 'furniture'), key=lambda sh: sh['top'])


def furniture_key(sh):
    name = sh['name'].strip() or '가구'
    block = sh['block']
    size = (round(block['w']), round(block['d']), round(block['zmax'] - block['zmin']))
    return (sh['spec'], name, *size)


kinds = {}
for sh in furn:
    key = furniture_key(sh)
    k = kinds.setdefault(key, {'count': 0, 'name': sh['name'], 'rooms': {}, 'product': sh['product'], **sh['block']})
    k['count'] += 1
    room = sh['room'] or '미분류'
    k['rooms'][room] = k['rooms'].get(room, 0) + 1
order = sorted(kinds, key=lambda n: (-kinds[n]['count'], -kinds[n]['w'] * kinds[n]['d'],
                                     kinds[n]['name'], min(kinds[n]['rooms']), n[0], n[2:]))
for i, n in enumerate(order, 1):
    kinds[n]['num'] = i
for sh in furn:
    sh['num'] = kinds[furniture_key(sh)]['num']

# ---------------------------------------------------------------- extents and SVG
allpts = [p for l in walls + loops + c_loops for p in l] + [p for l in open_lines + c_lines for p in l] + [p for r in rooms for p in r['poly']]
xs, ys = [p[0] for p in allpts], [p[1] for p in allpts]
x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
W, H = x1 - x0, y1 - y0
unit = max(W, H) / 100                 # text and line sizes follow the plan size (≈ 1 % of the long side)
pad = unit * 9.5                       # room for three dimension strings on every side
fs, sw = unit * 1.3, unit * 0.08
# Furniture schedule below the plan: repeated products share one row.
lfs = fs * 0.62
info_w = max(unit * 29, 1500)
furniture_row_h = lfs * 1.9                  # columns and rows: plan_layout() below
cad_data = {
    'project': TITLE, 'scale': '1:100', 'unit': 'mm',
    'plan': {'width': round(W), 'depth': round(H), 'cut': round(CUT_M * 1000),
             'area': round(sum(area_mm2(r['poly']) for r in rooms) / 1e6, 2)},
    'rooms': [{'name': str(r['label'] or tour.get(r['id']) or f'공간 {index}'),
               'size': [round(v) for v in np.ptp(r['poly'], axis=0)],
               'area': round(area_mm2(r['poly']) / 1e6, 2)} for index, r in enumerate(rooms, 1)],
    'openings': [{k: v for k, v in item.items() if k not in ('lo', 'hi')} for item in openings],
    'elevations': {},
}
# Architectural lines form the backdrop of the interior view. Furniture keeps its installed
# orientation and elevation, and is drawn far to near so the foreground pieces stay visible.
elevations, elevation_blocks = [], {}
if elevation_parts:
    coords = np.concatenate([co for co, _ in elevation_parts]) * MM
    offsets = np.cumsum([0] + [len(co) for co, _ in elevation_parts[:-1]])
    faces = np.concatenate([tri + off for (_, tri), off in zip(elevation_parts, offsets)])
    if len(faces):
        for code, title, axis, depth, sign in (('A', '실내 정면도', 0, 1, -1), ('B', '실내 우측면도', 1, 0, 1)):
            view = make_block(np.column_stack((coords[:, axis], -coords[:, 2], sign * coords[:, depth])), faces)
            if not view['loops']:
                continue
            placements, measures = [], []
            for sh in furn:
                a, b, c, d, x, y = sh['xf']
                bid = sh['block']['id']
                # Reuse the rotated projection for chairs and other repeated products.
                key = (axis, bid, round(a, 6), round(b, 6))
                if key not in elevation_blocks:
                    points, triangles = block_geometry[bid]
                    px, py = points[:, 0], points[:, 1]
                    horizontal = (px*a + py*c, -px*b - py*d)
                    projection = np.column_stack((horizontal[axis], -points[:, 2], sign * horizontal[depth]))
                    block = make_block(projection, triangles)
                    elevation_blocks[key] = (f'e{len(elevation_blocks)}', block)
                draw_id, block = elevation_blocks[key]
                # The plan stores -Y as its downward coordinate.
                centre = ((min(p[0] for p in sh['poly']) + max(p[0] for p in sh['poly']))/2,
                          -(min(p[1] for p in sh['poly']) + max(p[1] for p in sh['poly']))/2)
                if block['loops']:
                    offset = (x, -y)[axis]
                    placements.append((sign * centre[depth], draw_id, offset, -sh['z'],
                                       str(sh['placement']), str(sh['num']),
                                       block['xmin'] + offset, block['ymin'] - sh['z'], block['w'], block['d']))
                    left = block['xmin'] + offset
                    measures.append((str(sh['num']), left, left + block['w'],
                                     sh['z'] + sh['block']['zmin'], sh['z'] + sh['block']['zmax'], sh['placement']))
            for item in openings:
                lo, hi = item['lo'], item['hi']
                if item['width'] > 0 and hi[axis] - lo[axis] >= item['width'] * .55:
                    measures.append((item['id'], lo[axis], hi[axis], lo[2], hi[2], ''))
            cad_data['elevations'][title] = {
                'code': code, 'width': round(view['w']), 'height': round(view['d']),
                'items': [{'id': key, 'width': round(right - left), 'height': round(top - base),
                           'base': round(base - z0 * MM)} for key, left, right, base, top, _ in sorted(measures, key=lambda m: m[1])],
            }
            elevations.append((code, title, axis, view, sorted(placements), measures))
# ---- A3 landscape sheets (420 : 297): the plan, then one per elevation, stacked with a gap. All sheets share one
# size (the largest content decides; the ratio stays 420 : 297). 1 unit = 1 mm.
RATIO = 420 / 297
EDGE_OUT, EDGE_IN = unit * 1.5, unit * 2.6           # outer (bold) and inner border, inset from the sheet edge
FRAME = EDGE_IN + unit * 2                           # sheet edge to the drawing area
TC_W = info_w                                        # title column on the right
SHEET_GAP = unit * 6
TODAY = __import__('datetime').date.today().isoformat()
def text_w(text, size):
    return sum(size * (1.0 if ord(ch) > 0x2e80 else 0.6) for ch in text)


opening_fs = fs * .52
opening_size_w = max([text_w('폭 × 높이', opening_fs)] +
                     [text_w(f'{fmt(item["width"])} × {fmt(item["height"])}', opening_fs) for item in openings])
opening_base_w = max([text_w('하단', opening_fs)] + [text_w(fmt(item['base']), opening_fs) for item in openings])
opening_cols = (unit * .6, unit * 3.0, unit * 5.4, unit * 5.4 + opening_size_w + unit * .6)
SCHED_W = opening_cols[3] + opening_base_w + unit if openings else 0  # content-sized opening schedule (one column)
SCHED_GAP = unit * 1.5
KF = min(unit * 34 / W, unit * 20 / H)               # key plan scale
KBOX_W, KBOX_H = W * KF + unit * 6, H * KF + unit * 9
BAND_H = max(KBOX_H, unit * 6) + unit * 2            # caption + key plan band under an elevation, and its gap
ev_sizes = [(max(v['w'] + 2 * pad, unit * 34 + KBOX_W), v['d'] + 2 * pad + BAND_H) for _, _, _, v, _, _ in elevations]


def sheet_for(aw, ah):
    """Smallest sheet width whose drawing area holds aw x ah (and every elevation sheet's content)."""
    need_w = max([aw] + [w_ for w_, _ in ev_sizes])
    need_h = max([ah] + [h_ for _, h_ in ev_sizes])
    return max(need_w + 2 * FRAME + TC_W, (need_h + 2 * FRAME) * RATIO, (unit * 60 + 2 * EDGE_IN) * RATIO)


# Plan block: the walls with their dimension strings, grown to hold furniture that stands outside every room near the
# building (BDCG: a bench, tables and a rug 5-9 m right of the wall, which the opening schedule used to cover). Strays
# further out than half the plan's long side don't stretch the sheet.
reach = max(W, H) * .5
near = [sh['poly'] for sh in furn
        if min(p[0] for p in sh['poly']) > x0 - reach and max(p[0] for p in sh['poly']) < x1 + reach
        and min(p[1] for p in sh['poly']) > y0 - reach and max(p[1] for p in sh['poly']) < y1 + reach]
BX0 = min([x0 - pad] + [p[0] - unit for q in near for p in q])
BX1 = max([x1 + pad] + [p[0] + unit for q in near for p in q])
BY0 = min([y0 - pad] + [p[1] - unit for q in near for p in q])
BY1 = max([y1 + pad] + [p[1] + unit for q in near for p in q])   # scale bar and caption go under this
PW, PH = BX1 - BX0, BY1 - BY0 + unit * 9                         # plan block with its scale bar and caption
GAP = unit * 2                                                   # plan block to a schedule


def short(text, n):
    return text if len(text) <= n else text[:n - 1] + '…'


def furniture_row_w(k):
    """Width a furniture schedule row needs: badge, then the name line or the size · room line, whichever is longer."""
    rooms_ = list(k['rooms'])
    room = rooms_[0] + (f' 외 {len(rooms_) - 1}개 공간' if len(rooms_) > 1 else '')
    size = f'{fmt(k["w"])} × {fmt(k["d"])} × {fmt(k["zmax"] - k["zmin"])} mm'
    return lfs * 2.3 + max(text_w(f'{short(k["name"], 28)} × {k["count"]}', lfs * .78) * 1.05,
                           text_w(f'{size} · {short(room, 20)}', lfs * .62))


FMIN = max([unit * 12] + [furniture_row_w(kinds[n]) for n in order])  # narrowest furniture column that fits every row


def sched_size(cols):
    """Door / window schedule in `cols` columns: width and height of its box (title, headers, rows, margins)."""
    if not cols:
        return 0, 0
    return cols * SCHED_W + (cols - 1) * SCHED_GAP + unit * 2, unit * (7 + math.ceil(len(openings) / cols) * 2.1)


def furn_h(fcols):
    return (lfs * 3.6 + math.ceil(len(order) / fcols) * furniture_row_h + unit) if fcols else 0


# Sheet layout, filled edge to edge inside the border (a long door / window list used to run down one column and
# stretch the 420 : 297 sheet, leaving the plan a small corner of it - BDCG office: 106 openings, 96 m of list beside a
# 21 m deep plan):
#   'side'  - door / window schedule down the right, against the title column; furniture schedule under the plan
#   'under' - door / window schedule beside the plan; furniture schedule across the whole width at the bottom
# The smallest sheet over both layouts and every column count wins (so the plan is the largest part of it); then the
# schedules take the fewest columns that still fit that sheet, the furniture schedule spreads over the full width it
# has, and the plan sits centred in what is left.
col_opts = range(1, min(8, len(openings)) + 1) if openings else [0]
fc_opts = range(1, min(12, len(order)) + 1) if order else [0]
best = None
for c in col_opts:
    s_w, s_h = sched_size(c)
    sg = GAP if c else 0
    for fc in fc_opts:
        f_w, f_h = fc * FMIN, furn_h(fc)
        fg = GAP if fc else 0
        for rank, mode, aw, ah in ((1, 'side', max(PW, f_w) + sg + s_w, max(s_h, PH + fg + f_h)),
                                   (0, 'under', max(PW + sg + s_w, f_w), max(PH, s_h) + fg + f_h)):
            width = sheet_for(aw, ah)
            key = (round(width), rank, c, fc)
            if best is None or key < best[0]:
                best = (key, mode, width)
_, mode, sheet_w = best
sheet_h = sheet_w / RATIO
area_w, area_h = sheet_w - TC_W - 2 * FRAME, sheet_h - 2 * FRAME
sg, fg = (GAP if openings else 0), (GAP if order else 0)


def fill_cols(width):
    return max(1, min(len(order), int(width / FMIN))) if order else 0


if mode == 'side':
    sched_cols = next((c for c in col_opts if sched_size(c)[1] <= area_h + 1), col_opts[-1])
    left_w = area_w - sched_size(sched_cols)[0] - sg
    furniture_cols = fill_cols(left_w)
    TABLE_W = left_w
    plan_region = (0, 0, left_w, area_h - furn_h(furniture_cols) - fg)
else:
    furniture_cols = fill_cols(area_w)
    TABLE_W = area_w
    top_h = area_h - furn_h(furniture_cols) - fg
    sched_cols = next((c for c in col_opts if sched_size(c)[1] <= top_h + 1 and PW + sg + sched_size(c)[0] <= area_w + 1),
                      col_opts[-1])
    plan_region = (0, 0, area_w - sched_size(sched_cols)[0] - sg, top_h)
SCHED_BOX_W, SCHED_BOX_H = sched_size(sched_cols)
sched_rows = math.ceil(len(openings) / sched_cols) if openings else 0
furniture_rows = math.ceil(len(order) / furniture_cols) if furniture_cols else 0
furniture_table_h = furn_h(furniture_cols)
furniture_col_w = TABLE_W / furniture_cols if furniture_cols else 0
# the plan block centred in its region fixes where the sheet lies around the (fixed, 1 unit = 1 mm) plan
AX0 = BX0 - plan_region[0] - (plan_region[2] - PW) / 2          # drawing area's top left corner
AY0 = BY0 - plan_region[1] - (plan_region[3] - PH) / 2
sheet_x, sheet_y0 = AX0 - FRAME, AY0 - FRAME
SCHED_X, SCHED_Y = AX0 + area_w - SCHED_BOX_W, AY0               # against the title column
TABLE_X, TABLE_Y = AX0, AY0 + area_h - furniture_table_h         # along the bottom border
n_sheets = 1 + len(elevations)
sheet_pos = [(sheet_x, sheet_y0 + i * (sheet_h + SHEET_GAP)) for i in range(n_sheets)]
vb = (sheet_x, sheet_y0, sheet_w, n_sheets * sheet_h + (n_sheets - 1) * SHEET_GAP)


out = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
       f'viewBox="{vb[0]:.0f} {vb[1]:.0f} {vb[2]:.0f} {vb[3]:.0f}" '
       f'data-mm-per-meter="{MM * 10:.8f}" data-unit="{unit:.2f}" data-sw="{sw:.2f}" data-fs="{fs:.2f}" '
       f'data-plan-box="{sheet_x:.1f} {sheet_y0:.1f} {sheet_w:.1f} {sheet_h:.1f}" '
       f'width="{vb[2] / 100:.2f}mm" height="{vb[3] / 100:.2f}mm" '          # printed at 1:100
       f'font-family="Pretendard, Apple SD Gothic Neo, Noto Sans KR, sans-serif">',
       '<title>인테리어 도면</title>',
       '<metadata id="cad-data">' + html.escape(json.dumps(cad_data, ensure_ascii=False)) + '</metadata>',
       f'<desc>1 unit = 1 mm. Walls cut at {CUT_M:g} m. {html.escape(TITLE)}</desc>',
       f'<rect x="{vb[0]:.0f}" y="{vb[1]:.0f}" width="{vb[2]:.0f}" height="{vb[3]:.0f}" fill="#dfe3ea"/>']
out += [f'<rect x="{px_:.1f}" y="{py_:.1f}" width="{sheet_w:.1f}" height="{sheet_h:.1f}" fill="#fff"/>' for px_, py_ in sheet_pos]
# rooms: light fill + outline
out.append(f'<g id="rooms" fill="#f6f7f9" stroke="#c9ccd2" stroke-width="{sw:.1f}">')
out += [f'<path d="{path(r["poly"])}"/>' for r in rooms]
out.append('</g>')
# furniture under the walls: one block per product in <defs>, placed with <use>
used = {}
for sh in shapes:
    if sh['kind'] == 'furniture':
        used[sh['block']['id']] = sh['block']
out.append('<defs>')
for bid, blk in used.items():
    out.append(f'<g id="{bid}">')
    if blk['loops']:
        out.append(f'<path fill="#fff" fill-rule="evenodd" stroke="#4b5160" stroke-width="{sw * 1.1:.1f}" '
                   f'd="{" ".join(path(l) for l in blk["loops"])}"/>')
    if blk['lines']:
        out.append(f'<path fill="none" stroke="#9aa1ad" stroke-width="{sw * 0.7:.1f}" '
                   f'd="{" ".join(path(l, False) for l in blk["lines"])}"/>')
    out.append('</g>')
out.append('</defs>')
out.append('<g id="furniture" stroke-linejoin="round" stroke-linecap="round">')
for sh in furn:
    xf = ' '.join(f'{v:.4f}' if i < 4 else f'{v:.1f}' for i, v in enumerate(sh['xf']))
    blk = sh['block']
    obb = xf_apply(sh['xf'], [(blk['xmin'], blk['ymin']), (blk['xmin'] + blk['w'], blk['ymin']),
                              (blk['xmin'] + blk['w'], blk['ymin'] + blk['d']), (blk['xmin'], blk['ymin'] + blk['d'])])
    obb_attr = ' '.join(f'{px_:.0f},{py_:.0f}' for px_, py_ in obb)
    kind_ = kinds[furniture_key(sh)]
    placement = html.escape(str(sh['placement']), quote=True)
    out.append(f'<use data-piece="{sh["num"]}" data-placement="{placement}" '
               f'data-obb="{obb_attr}" data-dim="{kind_["w"]:.0f} {kind_["d"]:.0f}" '
               f'xlink:href="#{blk["id"]}" href="#{blk["id"]}" transform="matrix({xf})">'
               f'<title>{sh["num"]}. {html.escape(sh["name"])}</title></use>')
out.append('</g>')
out.append(f'<g id="openings" fill="#fff" stroke="#3d6fd8" stroke-width="{sw * 1.4:.1f}">')
out += [f'<path d="{path(sh["poly"])}"><title>{html.escape(sh["name"])}</title></path>' for sh in shapes if sh['kind'] == 'opening']
out.append('</g>')
# doors: frame, open leaf and the quarter-circle swing; windows: frame and two glass lines (planner 2D style)
out.append(f'<g id="door-window" fill="none" stroke="#3d6fd8" stroke-width="{sw * 1.4:.1f}" stroke-linejoin="round">')
for sym in symbols:
    t = f'<title>{html.escape(sym["name"])}</title>'
    if sym['kind'] == 'door':
        (cx, cy), (ox, oy), rad, sweep = sym['arc']
        (hx, hy), _ = sym['leaf']
        out.append(f'<g>{t}<path fill="#fff" d="{path(sym["frame"])}"/>'
                   f'<path stroke-width="{sw * 0.9:.1f}" d="M{cx:.1f} {cy:.1f}A{rad:.1f} {rad:.1f} 0 0 {sweep} {ox:.1f} {oy:.1f}"/>'
                   f'<path stroke-width="{sw * 2.2:.1f}" d="M{hx:.1f} {hy:.1f}L{ox:.1f} {oy:.1f}"/></g>')
    else:
        out.append(f'<g>{t}<path fill="#fff" d="{path(sym["frame"])}"/>'
                   + ''.join(f'<path d="{path(l, False)}"/>' for l in sym['lines']) + '</g>')
out.append('</g>')
# door / window numbers (D01, W01 ...) as in the opening schedule and the elevations
out.append(f'<g id="opening-tags" fill="#2c57b5" stroke="#fff" stroke-width="{sw * 3:.1f}" paint-order="stroke" '
           f'font-size="{fs * .5:.0f}" font-weight="700" text-anchor="middle" dominant-baseline="central">')
for sym in symbols:
    if sym.get('id'):
        fx, fy = np.mean(sym['frame'], axis=0)
        out.append(f'<text x="{fx:.0f}" y="{fy:.0f}">{sym["id"]}</text>')
out.append('</g>')
# walls: cut outlines filled black (even-odd keeps holes), loose cut lines stroked
out.append(f'<g id="walls" fill="#1b1d22" fill-rule="evenodd" stroke="#1b1d22" stroke-width="{sw * 1.6:.1f}" stroke-linejoin="miter">')
n_corner_gaps = 0
if loops or walls:
    # One winding for every piece: with nonzero filling, two overlapping pieces wound opposite ways cancel and the
    # overlap at a wall corner or a column showed as a white triangle (BDCGhiICQueJKZLCps-aew: 35 of 150 reversed).
    def same_winding(poly):
        signed = sum(poly[i - 1][0] * poly[i][1] - poly[i][0] * poly[i - 1][1] for i in range(len(poly)))
        return poly if signed >= 0 else poly[::-1]
    solid = [same_winding(l) for l in walls + loops]
    gaps = [same_winding(t) for t in corner_gaps(solid)]
    solid += gaps
    n_corner_gaps = len(gaps)
    out.append(f'<path fill-rule="nonzero" d="{" ".join(path(l) for l in solid)}"/>')
out += [f'<path fill="none" d="{path(l, False)}"/>' for l in open_lines if len(l) > 1]
out.append('</g>')
out.append(f'<g id="construction" fill="#d5d8de" fill-rule="evenodd" stroke="#1b1d22" stroke-width="{sw * 1.2:.1f}">')
if c_loops or blocks:
    out.append(f'<path d="{" ".join(path(l) for l in c_loops + blocks)}"/>')
out += [f'<path fill="none" d="{path(l, False)}"/>' for l in c_lines if len(l) > 1]
out.append('</g>')
# room labels: name, area, width x depth, at the roomiest spot of the room that no smaller room covers
# (an outer hall that holds the other rooms used to get its label on top of theirs)
def inside(poly, px, py):
    p = np.asarray(poly)
    x, y = p[:, 0], p[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    res = np.zeros(px.shape, bool)
    for a, b, c, d in zip(x, y, x2, y2):
        cross = ((b > py) != (d > py)) & (px < (c - a) * (py - b) / np.where(d == b, 1e-9, d - b) + a)
        res ^= cross
    return res


def edge_dist(polys, px, py):
    best = np.full(px.shape, np.inf)
    for poly in polys:
        p = np.asarray(poly)
        for (ax, ay), (bx, by) in zip(p, np.roll(p, -1, 0)):
            vx, vy = bx - ax, by - ay
            t = np.clip(((px - ax) * vx + (py - ay) * vy) / max(vx * vx + vy * vy, 1e-9), 0, 1)
            best = np.minimum(best, np.hypot(px - ax - t * vx, py - ay - t * vy))
    return best


def label_spot(r):
    poly = r['poly']
    rx, ry = [p[0] for p in poly], [p[1] for p in poly]
    gx, gy = np.meshgrid(np.linspace(min(rx), max(rx), 48), np.linspace(min(ry), max(ry), 48))
    px, py = gx.ravel(), gy.ravel()
    ok = inside(poly, px, py)
    a = area_mm2(poly)
    inner = [o['poly'] for o in rooms if o is not r and area_mm2(o['poly']) < a
             and inside(poly, np.array([o['poly'][0][0]]), np.array([o['poly'][0][1]]))[0]]
    for q in inner:
        ok &= ~inside(q, px, py)
    if not ok.any():
        return (min(rx) + max(rx)) / 2, (min(ry) + max(ry)) / 2, None
    # keep the room name off the furniture where the room has free floor
    near = [s['poly'] for s in furn if min(p[0] for p in s['poly']) < max(rx) and max(p[0] for p in s['poly']) > min(rx)
            and min(p[1] for p in s['poly']) < max(ry) and max(p[1] for p in s['poly']) > min(ry)]
    free = ok.copy()
    for q in near:
        free &= ~inside(q, px, py)
    walls_only = inner
    if free.sum() >= 4:
        ok, inner = free, [*inner, *near]
    px, py = px[ok], py[ok]
    d = edge_dist([poly, *inner], px, py)
    i = int(np.argmax(d))
    # text size follows the distance to the walls (furniture only moves the spot)
    room_d = edge_dist([poly, *walls_only], px[i:i + 1], py[i:i + 1])[0]
    return float(px[i]), float(py[i]), float(room_d)


# room names first, so the furniture badges keep clear of them (drawn last, on top)
taken = []
room_labels = [f'<g id="labels" text-anchor="middle" fill="#1b1d22">']
for room_index, r in enumerate(rooms, 1):
    poly = r['poly']
    a = area_mm2(poly)
    rx = [p[0] for p in poly]
    ry = [p[1] for p in poly]
    cx, cy, room_px = label_spot(r)
    w, d = max(rx) - min(rx), max(ry) - min(ry)
    k = min(1.0, math.sqrt(a) / (unit * 14))               # small rooms get smaller text
    if room_px is not None:
        k = min(k, room_px / (unit * 5))                    # and text never runs over the walls
    name = r['label'] or tour.get(r['id'], '')
    lines = ([(name, 1.0, 700)] if name else []) + [(f'{a / 1e6:.1f}㎡', 0.85, 500), (f'{fmt(w)} × {fmt(d)}', 0.7, 400)]
    y = cy - (len(lines) - 1) * fs * k * 0.6
    half = max(text_w(t, fs * size * k) for t, size, _ in lines) / 2
    taken.append((cx - half, y - fs * k * 0.6, cx + half, y + (len(lines) - 0.5) * fs * k * 1.2))
    for line_index, (text, size, weight) in enumerate(lines):
        edit = f' data-edit="P:공간 이름:{room_index}"' if line_index == 0 and name else ''
        room_labels.append(f'<text x="{cx:.0f}" y="{y:.0f}" font-size="{fs * size * k:.0f}" font-weight="{weight}" '
                   f'dominant-baseline="middle"{edit}>{html.escape(text)}</text>')
        y += fs * k * 1.2
room_labels.append('</g>')


# furniture: the product number in a small dark badge, and the name when it fits inside the product.
# What stands highest is labelled first; a badge that would cover another one moves inside its product or is left
# to the furniture list.
out.append('<g id="furniture-labels" text-anchor="middle" font-weight="700">')
for sh in sorted(furn, key=lambda sh: -sh['top']):
    xs_, ys_ = [p[0] for p in sh['poly']], [p[1] for p in sh['poly']]
    bw, bh = max(xs_) - min(xs_), max(ys_) - min(ys_)
    cx, cy = (max(xs_) + min(xs_)) / 2, (max(ys_) + min(ys_)) / 2
    rb = min(max(min(bw, bh) * 0.28, unit * 0.25), unit * 0.6)
    if min(bw, bh) < rb * 2.2:
        continue                                                       # listed only in the legend
    name = short(sh['name'].strip(), 12)
    nfs = rb * 0.95
    with_name = name and text_w(name, nfs) < bw * 0.9 and bh > rb * 2 + nfs * 2.2
    half_w = max(rb, text_w(name, nfs) / 2 if with_name else 0)
    half_h = rb + (nfs * 1.6 if with_name else 0)
    spot = None
    for fx, fy in ((0, 0), (0, 0.25), (0, -0.25), (-0.25, 0), (0.25, 0)):
        px_, py_ = cx + fx * bw, cy + fy * bh
        box = (px_ - half_w, py_ - half_h, px_ + half_w, py_ + half_h)
        if not any(box[0] < t[2] and t[0] < box[2] and box[1] < t[3] and t[1] < box[3] for t in taken):
            spot = (px_, py_, box)
            break
    if spot is None:
        continue
    cx, cy, box = spot
    taken.append(box)
    by = cy - (nfs * 0.75 if with_name else 0)
    out.append(f'<circle data-piece="{sh["num"]}" data-placement="{html.escape(str(sh["placement"]), quote=True)}" '
               f'cx="{cx:.0f}" cy="{by:.0f}" r="{rb:.0f}" fill="#2b3240"/>'
               f'<text x="{cx:.0f}" y="{by:.0f}" font-size="{rb * 1.1:.0f}" fill="#fff" '
               f'dominant-baseline="central">{sh["num"]}</text>')
    if with_name:
        out.append(f'<text data-edit="P:가구 이름:{sh["num"]}" x="{cx:.0f}" y="{by + rb + nfs * 0.8:.0f}" '
                   f'font-size="{nfs:.0f}" font-weight="500" '
                   f'fill="#4b5160" dominant-baseline="central">{html.escape(name)}</text>')
out.append('</g>')


out += room_labels


# Dimension strings on all four sides, CAD style (ticks, extension lines), from the wall out:
#   1 openings: the door / window openings in the outer wall and the wall pieces between them
#   2 rooms:    where the rooms meet that side (partition to partition)
#   3 overall:  the whole length
# A tier that adds nothing to the one outside it is left out. Segment text that does not fit is left out (the
# segment is still drawn); 1 unit = 1 mm.
SIDE_TOL = 400            # mm: how far past a room / opening edge to test for 'outside the building'


def dimension_chain(side, cuts, off, *, edit, bounds=None, scale=1):
    """One dimension string along a side ('top', 'bottom', 'left', 'right') through the cut coordinates."""
    cuts = sorted(cuts)
    horizontal = side in ('top', 'bottom')
    sgn = -1 if side in ('top', 'left') else 1
    bx0, by0, bx1, by1 = bounds if bounds is not None else (x0, y0, x1, y1)
    base = {'top': by0, 'bottom': by1, 'left': bx0, 'right': bx1}[side]
    line = base + sgn * off
    tsize = fs * .7 * scale
    o = []
    for c in cuts:                                   # extension line from near the plan to just past the line
        if horizontal:
            o.append(f'<path d="M{c:.0f},{base + sgn * unit:.0f} V{line + sgn * unit * .6:.0f}"/>')
        else:
            o.append(f'<path d="M{base + sgn * unit:.0f},{c:.0f} H{line + sgn * unit * .6:.0f}"/>')
        t = unit * .5                                 # 45 degree tick
        o.append(f'<path d="M{(c - t) if horizontal else (line - t):.0f},{(line + t) if horizontal else (c + t):.0f} '
                 f'L{(c + t) if horizontal else (line + t):.0f},{(line - t) if horizontal else (c - t):.0f}"/>')
    a, b = cuts[0], cuts[-1]
    o.append(f'<path d="M{a:.0f},{line:.0f} H{b:.0f}"/>' if horizontal else f'<path d="M{line:.0f},{a:.0f} V{b:.0f}"/>')
    for i, (p, q) in enumerate(zip(cuts, cuts[1:]), 1):
        text = fmt(q - p)
        if q - p < text_w(text, tsize) * 1.15:
            continue                                  # too short for its number
        m = (p + q) / 2
        ty = line - unit * .6 if horizontal else m
        tx = m if horizontal else line - unit * .6
        rot = '' if horizontal else f' transform="rotate(-90 {tx:.0f} {ty:.0f})"'
        o.append(f'<text data-edit="{edit}:{i}" data-numeric="1" x="{tx:.0f}" y="{ty:.0f}" '
                 f'stroke="none" text-anchor="middle" font-size="{tsize:.0f}"{rot}>{text}</text>')
    return o


def merged(cuts, gap=40):
    out_ = []
    for c in sorted(cuts):
        if not out_ or c - out_[-1] > gap:
            out_.append(c)
    return out_


def side_cuts(side):
    horizontal = side in ('top', 'bottom')
    lo, hi = (x0, x1) if horizontal else (y0, y1)

    room_polys = [r['poly'] for r in rooms]

    def outside(px, py):
        return not any(inside(q, np.array([px]), np.array([py]))[0] for q in room_polys)

    def near(xs, ys):
        """On the outer wall of this side: a step past it, toward the side, is outside every room (an inner
        room or a window in a wall set back from the plan edge counts too, not only those at the edge)."""
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        step = SIDE_TOL
        if side == 'top':
            return outside(cx, min(ys) - step)
        if side == 'bottom':
            return outside(cx, max(ys) + step)
        if side == 'left':
            return outside(min(xs) - step, cy)
        return outside(max(xs) + step, cy)

    def span(poly):
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        return (xs, ys), ((min(xs), max(xs)) if horizontal else (min(ys), max(ys)))

    room_c, open_c = [lo, hi], [lo, hi]
    for r in rooms:
        (xs, ys), (a, b) = span(r['poly'])
        if near(xs, ys):
            room_c += [a, b]
    for poly in [s['frame'] for s in symbols] + [s['poly'] for s in shapes if s['kind'] == 'opening']:
        (xs, ys), (a, b) = span(poly)
        if near(xs, ys) and b - a > 300:              # doors / windows, not frames seen end-on
            open_c += [a, b]
    # cuts closer than about half a text size merge: a big plan's ticks would otherwise pile up into a smudge
    clip = lambda cs: merged([min(max(c, lo), hi) for c in cs], gap=max(40, unit * 0.6))
    return clip(open_c), clip(room_c)


out.append(f'<g id="dimensions" stroke="#6b7079" stroke-width="{sw:.1f}" fill="#6b7079" font-size="{fs * .8:.0f}">')
n_dims = 0
for side in ('top', 'bottom', 'left', 'right'):
    opens, rcuts = side_cuts(side)
    tiers = [c for c in (opens, rcuts) if len(c) > 2]
    if len(tiers) == 2 and tiers[0] == tiers[1]:
        tiers = tiers[:1]
    for k, cuts in enumerate(tiers):
        out += dimension_chain(side, cuts, unit * (2.2 + 2.2 * k), edit=f'P:구간:{side}:{k}')
        n_dims += len(cuts) - 1
    out += dimension_chain(side, [x0, x1] if side in ('top', 'bottom') else [y0, y1],
                           unit * (2.2 + 2.2 * len(tiers)), edit=f'P:전체:{side}')
out.append('</g>')
# scale bar (1 m) and title
sb_y = BY1 + unit
out.append(f'<g id="legend" fill="#1b1d22" font-size="{fs * .75:.0f}">'
           f'<rect x="{x0:.0f}" y="{sb_y:.0f}" width="1000" height="{unit * .5:.0f}"/>'
           f'<text data-edit="P:범례:축척 막대" x="{x0 + 1000 + unit:.0f}" y="{sb_y + unit * .5:.0f}">1 m</text>'
           f'<text data-edit="P:범례:도면 설명" x="{x1:.0f}" y="{sb_y + unit * .5:.0f}" text-anchor="end">단위 mm · 1:100 · 벽 단면 {CUT_M:g} m · '
           f'바닥 면적 {cad_data["plan"]["area"]:g} ㎡ · 공간 {len(rooms)}개 · 문 · 창 {len(openings)}개</text></g>')
# Furniture schedule along the bottom border: number, name, count, and dimensions. Like every schedule on the sheets it
# is a data-layout="table" group of parts the viewer can lay out again in a box the user drags (move / resize / hide):
# a title, one header per column and one cell per row, each placed by its own transform with local coordinates inside.
# data-cell is a cell's natural size, data-head the title + header height above the first row, data-tail the space
# under the last, data-gap the space between columns and data-pad the margin left and right. data-stretch marks what
# widens with a column (a rect's width, a path's H).
def table_meta(cell_w, cell_h, head_h, gap, pad_, tail):
    return (f'data-layout="table" data-cell="{cell_w:.1f} {cell_h:.1f}" data-head="{head_h:.1f}" data-gap="{gap:.1f}" '
            f'data-pad="{pad_:.1f}" data-tail="{tail:.1f}"')


if order:
    table_x, table_y = TABLE_X, TABLE_Y
    table_view = (table_x, table_y, TABLE_W, furniture_table_h)
    out.append(f'<g id="furniture-list" data-layout-name="가구 일람표" '
               f'data-box="{table_view[0]:.1f} {table_view[1]:.1f} {table_view[2]:.1f} {table_view[3]:.1f}" '
               f'{table_meta(FMIN, furniture_row_h, lfs * 3.2, 0, 0, lfs * .4 + unit)} '
               f'font-size="{lfs:.0f}" fill="#1b1d22">'
               f'<g data-part="title" transform="translate({table_x:.1f} {table_y:.1f})">'
               f'<text data-edit="P:가구 목록:제목" x="0" y="{lfs * 1.1:.0f}" '
               f'font-size="{lfs * 1.15:.0f}" font-weight="700">가구 일람표 · 같은 가구는 수량으로 묶음</text></g>')
    for col in range(furniture_cols):
        x = table_x + col * furniture_col_w
        out.append(f'<g data-part="head" transform="translate({x:.1f} {table_y:.1f})">'
                   f'<path data-stretch="1" d="M0,{lfs*1.9:.0f} H{furniture_col_w:.0f}" stroke="#758196" stroke-width="{sw:.1f}"/>'
                   f'<text data-edit="P:가구 목록:머리글" x="{lfs*.15:.0f}" y="{lfs*2.7:.0f}" font-size="{lfs*.68:.0f}" fill="#4a596a">기호 · 품목 × 수량 · 규격 · 공간</text>'
                   f'<path data-stretch="1" d="M0,{lfs*3.15:.0f} H{furniture_col_w:.0f}" stroke="#cbd2dd" stroke-width="{sw*.7:.1f}"/></g>')
    for i, n in enumerate(order):
        k = kinds[n]
        col = i // furniture_rows
        row = i % furniture_rows
        x = table_x + col * furniture_col_w
        y = table_y + lfs * 3.2 + row * furniture_row_h
        size = f'{fmt(k["w"])} × {fmt(k["d"])} × {fmt(k["zmax"] - k["zmin"])} mm'
        room_counts = json.dumps(k['rooms'], ensure_ascii=False, separators=(',', ':'))
        room_names = list(k['rooms'])
        room_label = room_names[0] + (f' 외 {len(room_names) - 1}개 공간' if len(room_names) > 1 else '')
        spec = '' if n[0] is None else str(n[0])
        out.append(f'<g data-part="cell" transform="translate({x:.1f} {y:.1f})" data-row="{k["num"]}" data-spec="{html.escape(spec, quote=True)}" '
                   f'data-name="{html.escape(k["name"], quote=True)}" '
                   f'data-room="{html.escape(room_names[0], quote=True)}" '
                   f'data-room-counts="{html.escape(room_counts, quote=True)}" '
                   f'data-size="{html.escape(size, quote=True)}" data-count="{k["count"]}" '
                   f'data-product="{html.escape(str(k["product"] or ""), quote=True)}">'   # product id: viewer's picture
                   f'<title>{html.escape(k["name"])} × {k["count"]} · {html.escape(size)}</title>'
                   f'<rect data-stretch="1" x="0" y="0" width="{furniture_col_w:.0f}" height="{furniture_row_h:.0f}" '
                   f'rx="{lfs * .12:.1f}" fill="#fff" stroke="#cbd2dd" stroke-width="{sw * .7:.1f}"/>'
                   f'<circle cx="{lfs * .75:.0f}" cy="{furniture_row_h / 2:.0f}" r="{lfs * .6:.0f}" fill="#2b3240"/>'
                   f'<text x="{lfs * .75:.0f}" y="{furniture_row_h / 2:.0f}" fill="#fff" font-size="{lfs * .7:.0f}" font-weight="700" '
                   f'text-anchor="middle" dominant-baseline="central">{k["num"]}</text>'
                   f'<text data-edit="P:가구 이름:{k["num"]}" x="{lfs * 1.7:.0f}" y="{lfs * .8:.0f}" font-size="{lfs * .78:.0f}" dominant-baseline="central" font-weight="500">'
                   f'{html.escape(short(k["name"], 28))} <tspan fill="#344b7a" font-weight="700">× {k["count"]}</tspan></text>'
                   f'<text x="{lfs * 1.7:.0f}" y="{lfs * 1.55:.0f}" font-size="{lfs * .62:.0f}" fill="#6b7079" '
                   f'dominant-baseline="central">{html.escape(size)} · {html.escape(short(room_label, 20))}</text>')
        out.append('</g>')
    out.append('</g>')
if elevation_blocks:
    out.append('<defs>')
    for draw_id, block in elevation_blocks.values():
        if not block['loops']:
            continue
        out.append(f'<g id="{draw_id}" stroke-linejoin="round">'
                   f'<path fill="#fff" fill-rule="evenodd" stroke="#303846" stroke-width="{sw:.1f}" '
                   f'd="{" ".join(path(l) for l in block["loops"])}"/>'
                   f'<path fill="none" stroke="#7a8290" stroke-width="{sw*.7:.1f}" '
                   f'd="{" ".join(path(l,False) for l in block["lines"])}"/></g>')
    out.append('</defs>')
INK = '#162339'


def fit(text, size, width):
    return min(size, width / max(text_w(text, 1), 1e-9))


def sheet_frame(sx, sy, dnum, name, name_attr, key, sheet_no):
    """Double border (bold outside) and the title column of one sheet: project, note, revision, disciplines,
    drawing name, drawing number, sheet number, three signature cells and the date."""
    o = out.append
    o(f'<rect x="{sx+EDGE_OUT:.1f}" y="{sy+EDGE_OUT:.1f}" width="{sheet_w-2*EDGE_OUT:.1f}" height="{sheet_h-2*EDGE_OUT:.1f}" '
      f'fill="none" stroke="{INK}" stroke-width="{sw*4:.1f}"/>'
      f'<rect x="{sx+EDGE_IN:.1f}" y="{sy+EDGE_IN:.1f}" width="{sheet_w-2*EDGE_IN:.1f}" height="{sheet_h-2*EDGE_IN:.1f}" '
      f'fill="none" stroke="{INK}" stroke-width="{sw*1.3:.1f}"/>')
    cx, cy, ch = sx + sheet_w - EDGE_IN - TC_W, sy + EDGE_IN, sheet_h - 2 * EDGE_IN
    rows, acc = {}, 0.0
    for name_, frac in (('project', .13), ('note', .12), ('rev', .17), ('disc', .17), ('name', .09), ('dnum', .10),
                        ('sheet', .06), ('sign', .11), ('date', .05)):
        rows[name_] = (cy + acc * ch, frac * ch)
        acc += frac
    line = f'stroke="{INK}" stroke-width="{sw*1.1:.1f}"'
    thin = f'stroke="#8a95a5" stroke-width="{sw*.8:.1f}"'
    o(f'<g fill="{INK}" font-size="{fs*.4:.0f}">')
    o(f'<path d="M{cx:.1f},{cy:.1f} V{cy+ch:.1f}" {line}/>')
    for name_, (ry, rh) in rows.items():
        if name_ != 'project':
            o(f'<path d="M{cx:.1f},{ry:.1f} H{cx+TC_W:.1f}" {line}/>')

    def label(text, name_):
        o(f'<text data-edit="{key}:표제 항목:{text}" x="{cx+unit*.7:.1f}" y="{rows[name_][0]+unit*1.3:.1f}" fill="#4a596a">{text}</text>')

    def value(text, name_, y_off, size, attr='', anchor='middle', bold=False):
        x_ = cx + TC_W / 2 if anchor == 'middle' else cx + unit * .8
        weight = ' font-weight="700"' if bold else ''
        o(f'<text{attr} x="{x_:.1f}" y="{rows[name_][0]+y_off:.1f}" text-anchor="{anchor}" '
          f'font-size="{fit(text, size, TC_W-unit*2):.1f}"{weight} '
          f'dominant-baseline="central">{html.escape(text)}</text>')

    label('NAME OF PROJECT', 'project')
    # logo slot: the viewer puts the user's logo here (an <image> with a data URI), fitted into the box
    lx_, ly_ = cx + unit * 1.2, rows['project'][0] + unit * 2.4
    lh_ = rows['project'][1] * .58 - fs * .8 - unit * 2.4
    if lh_ > unit * 2:
        o(f'<g data-logo-slot="{lx_:.1f} {ly_:.1f} {TC_W - unit * 2.4:.1f} {lh_:.1f}"/>')
    value(TITLE or '인테리어', 'project', rows['project'][1] * .58, fs * 1.1, ' data-edit="P:프로젝트"', bold=True)
    label('NOTE', 'note')
    value('-', 'note', unit * 3.6, fs * .6, f' data-edit="{key}:비고"', 'start')
    label('REVISION', 'rev')
    ry, rh = rows['rev']
    step = (rh - unit * 2.2) / 6
    for i in range(6):
        yy = ry + unit * 2.2 + step * (i + 1)
        o(f'<path d="M{cx:.1f},{yy:.1f} H{cx+TC_W:.1f}" {thin}/>')
    value('-', 'rev', unit * 2.2 + step * .5, min(fs * .55, step * .7), f' data-edit="{key}:리비전"', 'start')
    ry, rh = rows['disc']
    step = rh / 5
    for i, text in enumerate(('토목 CIVIL ENGINEERING', '건축 ARCHITECTURAL', '구조 STRUCTURAL', '기계 MECHANICAL', '전기 ELECTRICAL')):
        o(f'<text data-edit="{key}:분야:{text}" x="{cx+unit*.7:.1f}" y="{ry+step*(i+.62):.1f}" font-size="{min(fs*.4, step*.5):.1f}" fill="#4a596a">{text}</text>')
        if i < 4:
            o(f'<path d="M{cx:.1f},{ry+step*(i+1):.1f} H{cx+TC_W:.1f}" {thin}/>')
    label('NAME OF DRAWING', 'name')
    value(name, 'name', rows['name'][1] * .62, fs * .9, name_attr, bold=True)
    label('DRAWING NO.', 'dnum')
    value(dnum, 'dnum', rows['dnum'][1] * .6, fs * 1.9, f' data-edit="{key}:도면 번호"', bold=True)
    label('SHEET NO.', 'sheet')
    value(sheet_no, 'sheet', rows['sheet'][1] * .62, fs * .75, f' data-edit="{key}:시트 번호"')
    ry, rh = rows['sign']
    cell = TC_W / 3
    for i, who in enumerate(('작성', '검토', '승인')):
        if i:
            o(f'<path d="M{cx+i*cell:.1f},{ry:.1f} V{ry+rh:.1f}" {line}/>')
        o(f'<text data-edit="{key}:서명 항목:{who}" x="{cx+i*cell+unit*.6:.1f}" y="{ry+unit*1.3:.1f}" fill="#4a596a">{who}</text>'
          f'<text data-edit="{key}:서명:{who}" x="{cx+i*cell+cell/2:.1f}" y="{ry+rh*.66:.1f}" text-anchor="middle" '
          f'font-size="{fs*.6:.1f}" dominant-baseline="central">-</text>')
    ry, rh = rows['date']
    o(f'<text data-edit="{key}:표제 항목:작성일 DATE" x="{cx+unit*.7:.1f}" y="{ry+rh*.55:.1f}" fill="#4a596a" dominant-baseline="central">작성일 DATE</text>'
      f'<text data-edit="{key}:작성일" x="{cx+TC_W-unit*.8:.1f}" y="{ry+rh*.55:.1f}" text-anchor="end" font-size="{fs*.62:.1f}" '
      f'dominant-baseline="central">{TODAY}</text>')
    o('</g>')


def caption_w(name):
    return unit * 5.4 + text_w(name, fs * 1.15) * 1.05


def caption(x, y, name, scale, key):
    """Drawing name under a view: circle marker, bold name and the scale (as in the sample sheets). The viewer can move
    and resize it (data-layout="scale": drawn again scaled into the box the user drags)."""
    r = unit * 1.7
    box = (x, y - r - unit * .3, caption_w(name), r + unit * 2.6)
    out.append(f'<g data-layout="scale" data-layout-key="{key}:도면 이름" data-layout-name="도면 이름 · {name}" data-box="{" ".join(f"{v:.1f}" for v in box)}" '
               f'transform="translate(0 0)" fill="{INK}"><circle cx="{x+r:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="none" stroke="{INK}" stroke-width="{sw*1.2:.1f}"/>'
               f'<path d="M{x:.1f},{y:.1f} H{x+2*r+unit*1.2:.1f}" stroke="{INK}" stroke-width="{sw*1.2:.1f}"/>'
               f'<text data-edit="{key}:도면 이름" x="{x+2*r+unit*2:.1f}" y="{y-unit*.2:.1f}" font-size="{fs*1.15:.0f}" font-weight="700">{name}</text>'
               f'<text data-edit="{key}:축척 표기" x="{x+2*r+unit*2:.1f}" y="{y+unit*1.7:.1f}" font-size="{fs*.55:.0f}">SCALE : {scale}</text></g>')


def key_plan(bx, by, axis, code):
    """KEYPLAN box: small plan with the viewing direction arrow (A looks up the page, B to the right)."""
    ix, iy = bx + unit * 3, by + unit * 3
    out.append(f'<g data-layout="scale" data-layout-key="{code}:키플랜" data-layout-name="키플랜 · {code}" data-box="{bx:.1f} {by:.1f} {KBOX_W:.1f} {KBOX_H:.1f}" transform="translate(0 0)">'
               f'<rect x="{bx:.1f}" y="{by:.1f}" width="{KBOX_W:.1f}" height="{KBOX_H:.1f}" fill="#fff" stroke="{INK}" stroke-width="{sw*1.2:.1f}"/>'
               f'<g transform="translate({ix:.1f} {iy:.1f}) scale({KF:.6f}) translate({-x0:.1f} {-y0:.1f})">'
               f'<path fill="#e7edf5" stroke="#8a95a5" stroke-width="{sw/KF:.1f}" d="{" ".join(path(r["poly"]) for r in rooms)}"/>'
               f'<path fill="#4a596a" fill-rule="nonzero" d="{" ".join(path(l) for l in walls + loops)}"/></g>')
    mx, my, la = ix + W * KF / 2, iy + H * KF / 2, unit * 3.5
    head = unit * .9
    if axis == 0:
        d = f'M{mx:.1f},{my+la:.1f} V{my-la:.1f} M{mx-head*.6:.1f},{my-la+head:.1f} L{mx:.1f},{my-la:.1f} L{mx+head*.6:.1f},{my-la+head:.1f}'
        tx, ty, anchor = mx + unit * .5, my - la - unit * .2, 'start'
    else:
        d = f'M{mx-la:.1f},{my:.1f} H{mx+la:.1f} M{mx+la-head:.1f},{my-head*.6:.1f} L{mx+la:.1f},{my:.1f} L{mx+la-head:.1f},{my+head*.6:.1f}'
        tx, ty, anchor = mx + la + unit * .4, my - unit * .5, 'start'
    out.append(f'<path d="{d}" fill="none" stroke="#253c68" stroke-width="{sw*2.5:.1f}"/>'
               f'<text data-edit="{code}:키플랜:방향 글자" x="{tx:.1f}" y="{ty:.1f}" text-anchor="{anchor}" font-size="{fs:.0f}" font-weight="700" fill="#253c68">{code}</text>'
               f'<text data-edit="{code}:키플랜:제목" x="{bx+KBOX_W-unit:.1f}" y="{by+KBOX_H-unit*1.6:.1f}" text-anchor="end" font-size="{fs*.9:.0f}" '
               f'font-weight="700" fill="{INK}">KEYPLAN</text></g>')


# Door / window schedule against the title column, in sched_cols columns (a layout table, see the furniture schedule).
if openings:
    tx, step = SCHED_X + unit, SCHED_W + SCHED_GAP
    head_h = lfs * 1.2 + unit * 3.9
    out.append(f'<g id="opening-schedule" data-view-name="문 · 창 일람표" data-layout-name="문 · 창 일람표" '
               f'data-box="{SCHED_X:.1f} {SCHED_Y:.1f} {SCHED_BOX_W:.1f} {SCHED_BOX_H:.1f}" '
               f'{table_meta(SCHED_W, unit * 2.1, head_h, SCHED_GAP, unit, unit * 3.1 - lfs * 1.2)} '
               f'fill="{INK}" font-size="{opening_fs:.0f}">'
               f'<g data-part="title" transform="translate({tx:.1f} {SCHED_Y:.1f})"><text data-edit="P:일람표:제목" x="0" y="{lfs * 1.2:.1f}" '
               f'font-weight="700" font-size="{fs*.74:.0f}">문 · 창 일람표</text></g>')
    for k in range(sched_cols):
        out.append(f'<g data-part="head" transform="translate({tx + k * step:.1f} {SCHED_Y:.1f})">')
        for c, label_ in zip(opening_cols, ('번호', '종류', '폭 × 높이', '하단')):
            # one key for a header in every column: renaming it renames them all
            out.append(f'<text data-edit="P:일람표:머리글:{label_}" x="{c:.1f}" y="{lfs * 1.2 + unit * 2.6:.1f}" fill="#4a596a">{label_}</text>')
        out.append('</g>')
    for i, item in enumerate(openings):
        k, r = divmod(i, sched_rows)
        out.append(f'<g data-part="cell" transform="translate({tx + k * step:.1f} {SCHED_Y + head_h + r * unit * 2.1:.1f})">'
                   f'<path data-stretch="1" d="M0,0 H{SCHED_W:.1f}" stroke="#c4ccd8" stroke-width="{sw*.6:.1f}"/>'
                   f'<text x="{opening_cols[0]:.1f}" y="{unit * 1.3:.1f}">{item["id"]}</text>'
                   f'<text x="{opening_cols[1]:.1f}" y="{unit * 1.3:.1f}">{"문" if item["kind"] == "door" else "창"}</text>'
                   f'<text x="{opening_cols[2]:.1f}" y="{unit * 1.3:.1f}">{fmt(item["width"])} × {fmt(item["height"])}</text>'
                   f'<text x="{opening_cols[3]:.1f}" y="{unit * 1.3:.1f}">{fmt(item["base"])}</text></g>')
    out.append('</g>')
caption(x0, BY1 + unit * 5.3, 'FLOOR PLAN', '1/100', 'P')
sheet_frame(sheet_x, sheet_y0, 'D - 01', '평면도', ' data-edit="P:도면 제목"', 'P', f'1 / {n_sheets}')

# Elevation sheets fill their border too: the elevation at the largest usual scale that fits (on a sheet printed at
# 1/100 a 1/50 view is drawn twice as large; its text and line sizes stay those of the other sheets), centred above a
# band along the bottom with the caption and the key plan (both can be moved in the viewer). The view is drawn in its
# own coordinates inside <g data-elev-scale transform="translate scale">.
STD_SCALES = (1, 4 / 3, 2, 10 / 3, 5)                        # 1/100, 1/75, 1/50, 1/30, 1/20
for idx, (code, title, axis, view, placements, measures) in enumerate(elevations, 1):
    sx_, sy_ = sheet_pos[idx]
    AX, AY = sx_ + FRAME, sy_ + FRAME
    cap_name = f'ELEVATION {code}'
    band_h = BAND_H - GAP
    f_ = max([1] + [c for c in STD_SCALES if view['w'] * c + 2 * pad <= area_w
                    and view['d'] * c + 2 * pad <= area_h - band_h - GAP])
    dw, dh = view['w'] * f_ + 2 * pad, view['d'] * f_ + 2 * pad
    top_h = area_h - band_h - GAP
    ox, oy = AX + (area_w - dw) / 2, AY + max(0, (top_h - dh) / 2)  # drawing block corner on the sheet
    band_y = AY + area_h - band_h
    saved_sizes = unit, fs, sw, pad
    unit, fs, sw, pad = unit / f_, fs / f_, sw / f_, pad / f_       # sizes inside the scaled view: as on paper
    vx, vy = view['xmin'], view['ymin']
    left, top = pad, pad
    right, bottom = left + view['w'], top + view['d']
    bounds = (left, top, right, bottom)
    dx, dy = left - vx, top - vy
    out.append(f'<g data-elev-scale="{f_:.4f}" transform="translate({ox:.1f} {oy:.1f}) scale({f_:.6f})">')
    out.append(f'<g data-elevation="{html.escape(title, quote=True)}" '
               f'transform="translate({dx:.2f} {dy:.2f})" stroke-linejoin="round">'
               f'<path fill="none" stroke="#838e9e" stroke-width="{sw:.1f}" d="{" ".join(path(l) for l in view["loops"])}"/>'
               f'<path fill="none" stroke="#b1bac7" stroke-width="{sw*.7:.1f}" d="{" ".join(path(l,False) for l in view["lines"])}"/>')
    for _, draw_id, x, y, placement, number, bx, by, bw, bh in placements:
        out.append(f'<use data-piece="{number}" data-placement="{html.escape(placement, quote=True)}" '
                   f'data-view-box="{bx:.2f} {by:.2f} {bw:.2f} {bh:.2f}" '
                   f'href="#{draw_id}" xlink:href="#{draw_id}" x="{x:.1f}" y="{y:.1f}"/>')
    out.append('</g>')
    tags = []
    radius = unit * .53
    for key, lo, hi, base, peak, placement in sorted(measures, key=lambda item: (not item[0].isdigit(), item[4] - item[3]), reverse=True):
        if peak - base < radius * 1.65:
            continue
        cx, cy = dx + (lo + hi) / 2, dy - (base + peak) / 2
        if not (left < cx < right and top < cy < bottom):
            continue
        if any(math.hypot(cx-x, cy-y) < radius*2.8 for x, y in tags):
            continue
        tags.append((cx, cy))
        if key.isdigit():
            item_attr = (f' data-piece="{key}" data-placement="{html.escape(str(placement), quote=True)}"'
                         f' data-elevation="{html.escape(title, quote=True)}"'
                         f' data-ext="{dx + lo:.0f} {dx + hi:.0f} {dy - peak:.0f} {dy - base:.0f}"')
            out.append(f'<circle{item_attr} cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" fill="#e7eef8" stroke="#3e506a" stroke-width="{sw*.6:.1f}"/>')
        else:
            out.append(f'<rect x="{cx-radius*1.45:.1f}" y="{cy-radius*.85:.1f}" width="{radius*2.9:.1f}" height="{radius*1.7:.1f}" fill="#eef3f9"/>')
        out.append(f'<text x="{cx:.1f}" y="{cy:.1f}" font-size="{fs*.51:.1f}" dominant-baseline="central" '
                   f'text-anchor="middle" fill="#253c68">{key}</text>')
    out.append(f'<g stroke="#4a596a" fill="#4a596a" stroke-width="{sw:.1f}">')
    opening_edges = [t + dx for key, lo, hi, _, _, _ in measures if key[0] in 'DW' for t in (lo, hi)]
    furniture_edges = [t + dx for key, lo, hi, _, _, _ in measures if key.isdigit() for t in (lo, hi)]
    levels = [dy - t for _, _, _, lo, hi, _ in measures for t in (lo, hi)]
    for side, edges, ends, tier, label in (
            ('top', opening_edges, (left, right), 2.5, '문·창 위치'),
            ('top', [], (left, right), 5, '전체 폭'),
            ('bottom', furniture_edges, (left, right), 2.5, '가구 위치'),
            ('left', levels, (top, bottom), 2.5, '높이 구간'),
            ('left', [], (top, bottom), 5, '전체 높이'),
            ('right', [], (top, bottom), 4.5, '전체 높이 오른쪽')):
        low, high = ends
        cuts = [low, *merged([t for t in edges if low+unit < t < high-unit], gap=unit), high]
        if edges and len(cuts) < 3:
            continue
        out += dimension_chain(side, cuts, unit*tier, edit=f'{code}:{label}', bounds=bounds, scale=.88)
    floor_y = dy - z0 * MM
    out.append(f'<path d="M{left:.1f},{floor_y:.1f} H{right+unit*1.3:.1f}" stroke-dasharray="{unit*.28:.1f} {unit*.18:.1f}"/>'
               f'<text x="{right+unit*1.5:.1f}" y="{floor_y:.1f}" stroke="none" font-size="{fs*.58:.1f}">±0</text></g>')
    out.append('</g>')
    unit, fs, sw, pad = saved_sizes
    # bottom band: caption on the left, key plan on the right
    caption(AX + unit * .5, band_y + band_h - unit * 3, cap_name, f'1/{round(100 / f_)}', code)
    key_plan(AX + area_w - KBOX_W, AY + area_h - KBOX_H, axis, code)
    name_attr = (f' data-view-name="{title}" data-code="{code}" data-edit="{code}:도면 제목" '
                 f'data-box="{sx_:.1f} {sy_:.1f} {sheet_w:.1f} {sheet_h:.1f}"')
    sheet_frame(sx_, sy_, f'E - {idx:02d}', title, name_attr, code, f'{idx + 1} / {n_sheets}')
out.append(f'<!-- corner_gaps {n_corner_gaps} -->')
out.append('</svg>')
WEB.mkdir(parents=True, exist_ok=True)
(WEB / 'plan.svg').write_text('\n'.join(out), encoding='utf-8')
print('SCENE_PLAN', f'rooms {len(rooms)} walls {len(walls)} of {len(caps)}, columns {len(loops)}, '
      f'dimension segments {n_dims}, furniture {len(furn)} ({len(kinds)} kinds, {len(used)} blocks) openings {len(shapes) - len(furn)}, '
      f'corner gaps filled {n_corner_gaps}, {W / 1000:.1f} x {H / 1000:.1f} m')
