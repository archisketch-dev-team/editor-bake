"""CAD-style floor plan of the baked scene (web/plan.svg): walls cut at 1 m, doors / windows, furniture
outlines, room names with area and size, overall dimensions.

Run: blender -b <render-engine scene .blend> --python scene_plan.py -- <web_dir> [title]
Reads the same render-engine scene as the bake, so the plan matches the 3D exactly:
  walls      every mesh under 'structures' / 'construction' (not floor_ / roof_) cut by the plane 1 m above
             the floor. The cut pieces are chained into closed outlines and filled black; door openings are
             gaps because nothing is there at 1 m.
  rooms      floor_<roomId> meshes (idprop 'room': label, height): outline, name, area (m2), width x depth (mm)
  furniture  the products under 'items' and every collection instance, as the convex outline seen from above.
             Doors / windows get their own style; ceiling lights (bottom above 1.8 m) are left out.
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
MM = 100.0                    # scene units -> mm (scene units / 10 = metres, as the web export)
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
    tour = {r['id']: r['name'] for r in json.loads((WEB / 'scene_info.json').read_text())['rooms']}
except (OSError, ValueError, KeyError):
    tour = {}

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
structures = bpy.data.objects.get('structures')
for o in (structures.children_recursive if structures else []):
    if o.type != 'MESH' or o.hide_render or o.name.startswith(('floor_', 'roof_')):
        continue
    co, tri = world_mesh(o, depsgraph)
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
    (cols if 'column' in o.name else boxes).extend(cut_segments(co, tri, cut_z))
loops, open_lines = chain(cols)                  # columns: black like the walls
c_loops, c_lines = chain(boxes)                  # counters, boxes: grey
blocks = []

# ---------------------------------------------------------------- furniture / doors / windows (top view)
placements = []                                   # (class, name, world-space vertices)


def sample(co, limit=4000):
    return co if len(co) <= limit else co[np.linspace(0, len(co) - 1, limit).astype(int)]


items = bpy.data.objects.get('items')
for top in (items.children if items else []):
    meshes = [c for c in [top, *top.children_recursive] if c.type == 'MESH' and not c.hide_render]
    pts = [sample(world_mesh(m, depsgraph)[0]) for m in meshes]
    if pts:
        placements.append((str(prop(top, 'semanticClass')).lower(), prop(top, 'productName'), np.concatenate(pts)))
for inst in bpy.context.scene.objects:
    if inst.instance_type != 'COLLECTION' or not inst.instance_collection or inst.hide_render:
        continue
    col = inst.instance_collection
    base = np.array(inst.matrix_world @ Matrix.Translation(-col.instance_offset), np.float64)
    # the instancer carries the product props itself; fall back to the source objects
    src = inst if (prop(inst, 'semanticClass') or prop(inst, 'productName')) else next(
        (o for o in col.all_objects if prop(o, 'semanticClass') or prop(o, 'productName')), None)
    pts = []
    for o in col.all_objects:
        if o.type == 'MESH':
            co = sample(world_mesh(o, depsgraph)[0])      # o.matrix_world inside the collection space
            pts.append(co @ base[:3, :3].T + base[:3, 3])
    if pts:
        placements.append((str(prop(src, 'semanticClass')).lower() if src else '', prop(src, 'productName') if src else '',
                           np.concatenate(pts)))

shapes = []
for cls, name, co in placements:
    if co[:, 2].min() - z0 > CEILING_ITEM_M * 1000 / MM:
        continue
    poly = hull([plan(x, y) for x, y in np.round(co[:, :2], 3)])
    if len(poly) >= 3 and area_mm2(poly) > 2500:          # skip specks under 5 x 5 cm
        shapes.append(('opening' if cls in OPENING else 'furniture', name, poly))

# ---------------------------------------------------------------- extents and SVG
allpts = [p for l in walls + loops + c_loops for p in l] + [p for l in open_lines + c_lines for p in l] + [p for r in rooms for p in r['poly']]
xs, ys = [p[0] for p in allpts], [p[1] for p in allpts]
x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
W, H = x1 - x0, y1 - y0
unit = max(W, H) / 100                 # text and line sizes follow the plan size (≈ 1 % of the long side)
pad = unit * 9
vb = (x0 - pad, y0 - pad, W + 2 * pad, H + 2 * pad + unit * 4)
fs, sw = unit * 1.3, unit * 0.08

out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb[0]:.0f} {vb[1]:.0f} {vb[2]:.0f} {vb[3]:.0f}" '
       f'width="{vb[2] / 100:.0f}mm" height="{vb[3] / 100:.0f}mm" '          # printed at 1:100
       f'font-family="Pretendard, Apple SD Gothic Neo, Noto Sans KR, sans-serif">',
       '<title>도면</title>',
       f'<desc>1 unit = 1 mm. Walls cut at {CUT_M:g} m. {html.escape(TITLE)}</desc>',
       f'<rect x="{vb[0]:.0f}" y="{vb[1]:.0f}" width="{vb[2]:.0f}" height="{vb[3]:.0f}" fill="#fff"/>']
# rooms: light fill + outline
out.append(f'<g id="rooms" fill="#f6f7f9" stroke="#c9ccd2" stroke-width="{sw:.1f}">')
out += [f'<path d="{path(r["poly"])}"/>' for r in rooms]
out.append('</g>')
# furniture under the walls
out.append(f'<g id="furniture" fill="none" stroke="#8a8f98" stroke-width="{sw * 1.2:.1f}" stroke-linejoin="round">')
out += [f'<path d="{path(p)}"><title>{html.escape(n)}</title></path>' for k, n, p in shapes if k == 'furniture']
out.append('</g>')
out.append(f'<g id="openings" fill="#fff" stroke="#3d6fd8" stroke-width="{sw * 1.4:.1f}">')
out += [f'<path d="{path(p)}"><title>{html.escape(n)}</title></path>' for k, n, p in shapes if k == 'opening']
out.append('</g>')
# walls: cut outlines filled black (even-odd keeps holes), loose cut lines stroked
out.append(f'<g id="walls" fill="#1b1d22" fill-rule="evenodd" stroke="#1b1d22" stroke-width="{sw * 1.6:.1f}" stroke-linejoin="miter">')
if loops or walls:
    out.append(f'<path fill-rule="nonzero" d="{" ".join(path(l) for l in walls + loops)}"/>')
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
    px, py = px[ok], py[ok]
    d = edge_dist([poly, *inner], px, py)
    i = int(np.argmax(d))
    return float(px[i]), float(py[i]), float(d[i])


out.append(f'<g id="labels" text-anchor="middle" fill="#1b1d22">')
for r in rooms:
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
    for text, size, weight in lines:
        out.append(f'<text x="{cx:.0f}" y="{y:.0f}" font-size="{fs * size * k:.0f}" font-weight="{weight}" '
                   f'dominant-baseline="middle">{html.escape(text)}</text>')
        y += fs * k * 1.2
out.append('</g>')


# overall dimensions: top (width) and left (depth), CAD style with ticks
def dim(xa, ya, xb, yb, off, text):
    horizontal = abs(yb - ya) < 1
    o = []
    if horizontal:
        y = ya - off
        o.append(f'<path d="M{xa:.0f},{ya - unit:.0f} V{y - unit:.0f} M{xb:.0f},{yb - unit:.0f} V{y - unit:.0f} M{xa:.0f},{y:.0f} H{xb:.0f}"/>')
        o += [f'<path d="M{x - unit * .6:.0f},{y + unit * .6:.0f} L{x + unit * .6:.0f},{y - unit * .6:.0f}"/>' for x in (xa, xb)]
        o.append(f'<text x="{(xa + xb) / 2:.0f}" y="{y - unit * .8:.0f}" stroke="none" text-anchor="middle">{text}</text>')
    else:
        x = xa - off
        o.append(f'<path d="M{xa - unit:.0f},{ya:.0f} H{x - unit:.0f} M{xb - unit:.0f},{yb:.0f} H{x - unit:.0f} M{x:.0f},{ya:.0f} V{yb:.0f}"/>')
        o += [f'<path d="M{x - unit * .6:.0f},{y + unit * .6:.0f} L{x + unit * .6:.0f},{y - unit * .6:.0f}"/>' for y in (ya, yb)]
        cy = (ya + yb) / 2
        o.append(f'<text x="{x - unit * .8:.0f}" y="{cy:.0f}" stroke="none" text-anchor="middle" '
                 f'transform="rotate(-90 {x - unit * .8:.0f} {cy:.0f})">{text}</text>')
    return o


out.append(f'<g id="dimensions" stroke="#6b7079" stroke-width="{sw:.1f}" fill="#6b7079" font-size="{fs * .8:.0f}">')
out += dim(x0, y0, x1, y0, unit * 4, fmt(W))
out += dim(x0, y0, x0, y1, unit * 4, fmt(H))
out.append('</g>')
# scale bar (1 m) and title
sb_y = y1 + pad * .55
out.append(f'<g id="legend" fill="#1b1d22" font-size="{fs * .75:.0f}">'
           f'<rect x="{x0:.0f}" y="{sb_y:.0f}" width="1000" height="{unit * .5:.0f}"/>'
           f'<text x="{x0 + 1000 + unit:.0f}" y="{sb_y + unit * .5:.0f}">1 m</text>'
           f'<text x="{x1:.0f}" y="{sb_y + unit * .5:.0f}" text-anchor="end">{html.escape(TITLE)} · 단위 mm · 1:100 · 벽 단면 {CUT_M:g} m</text></g>')
out.append('</svg>')
WEB.mkdir(parents=True, exist_ok=True)
(WEB / 'plan.svg').write_text('\n'.join(out), encoding='utf-8')
print('SCENE_PLAN', f'rooms {len(rooms)} walls {len(walls)} of {len(caps)}, columns {len(loops)}, '
      f'furniture {sum(k == "furniture" for k, _, _ in shapes)} openings {sum(k == "opening" for k, _, _ in shapes)}, '
      f'{W / 1000:.1f} x {H / 1000:.1f} m')
