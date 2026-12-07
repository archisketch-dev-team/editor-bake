"""Separate ceiling parts whose horizontal faces lie in one plane over the same area (space_lm.py unwrap).

Two such faces shade each other in the bake: a ray leaving one hits the other at distance 0. Haegang
(2026-12-06): two ceiling-editor slabs, both 3.1497-3.6003 m, overlapped over the hall in front of the
entrance (5.9 m2) and over the study (13.2 m2). Each slab came out black where the other caught its rays,
and the viewer drew whichever won the depth test, flickering black (the polygon offset of #34 cannot order
two space faces). Parts are taken in name order; a part that shares a plane and area with one placed before
it moves STEP down until it shares none. The lowest face is the one seen from the room and nothing covers it
in the bake; the face above it is never seen. Works on mesh coordinates, so call it after transform_apply.
"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

MM = 0.01               # the scene unit is 0.1 m
SAME_PLANE = 0.05 * MM  # flat ceilings 0.3 mm above an edited ceiling (the planner's own order) are not a tie
STEP = 1.0 * MM         # 1 mm (2026-12-07): 24-bit depth with near 0.3 m still tells 1 mm apart 70 m away
MAX_STEPS = 8
CELL = 10 * MM          # sample spacing 1 cm at the finest ...
MAX_GRID = 128          # ... and at most 128 x 128 samples over the box two planes share
MIN_SAMPLES = 3         # samples on a shared edge or corner are not an overlap
UP = Vector((0, 0, 1))


def flat_planes(obj, with_area=False):
    """[(height, (min_x, min_y, max_x, max_y), BVHTree)] of the object's horizontal faces, one per plane
    (with_area: [(plane, summed face area)])."""
    me = obj.data
    co = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    faces = []
    for p in me.polygons:
        idx = list(p.vertices)
        z = co[idx, 2]
        if z.max() - z.min() <= SAME_PLANE:
            faces.append((float(z.mean()), idx, p.area))
    faces.sort(key=lambda f: f[0])
    groups = []
    for face in faces:
        if groups and face[0] - groups[-1][-1][0] <= SAME_PLANE:
            groups[-1].append(face)
        else:
            groups.append([face])
    planes = []
    for group in groups:
        used = sorted({i for _, idx, _ in group for i in idx})
        remap = {v: k for k, v in enumerate(used)}
        pts = co[used]
        tree = BVHTree.FromPolygons([Vector(p) for p in pts], [[remap[i] for i in idx] for _, idx, _ in group])
        box = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
        plane = (float(np.mean([z for z, _, _ in group])), box, tree)
        planes.append((plane, sum(area for _, _, area in group)) if with_area else plane)
    return planes


def shared_samples(a, b):
    """Grid samples covered by both planes (0 when they are not one plane or their boxes do not overlap)."""
    (za, ba, ta), (zb, bb, tb) = a, b
    if abs(za - zb) > SAME_PLANE:
        return 0
    x0, y0 = max(ba[0], bb[0]), max(ba[1], bb[1])
    x1, y1 = min(ba[2], bb[2]), min(ba[3], bb[3])
    if x1 <= x0 or y1 <= y0:
        return 0
    nx = int(min(MAX_GRID, max(1, (x1 - x0) / CELL)))
    ny = int(min(MAX_GRID, max(1, (y1 - y0) / CELL)))
    reach = 6 * SAME_PLANE
    both = 0
    for i in range(nx):
        x = x0 + (x1 - x0) * (i + 0.37) / nx   # off the round coordinates edges usually sit on
        for j in range(ny):
            y = y0 + (y1 - y0) * (j + 0.61) / ny
            if ta.ray_cast(Vector((x, y, za - reach / 2)), UP, reach)[0] is not None \
                    and tb.ray_cast(Vector((x, y, zb - reach / 2)), UP, reach)[0] is not None:
                both += 1
    return both


def move(obj, dz):
    me = obj.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    co[:, 2] += dz
    me.vertices.foreach_set('co', co.ravel())
    me.update()


def separate(parts, kind):
    """Move ceiling parts (kind(obj) > 0) apart, see the module text.
    Returns {name: {'mm': moved down, 'over': parts it shared a plane with, 'left': still shared after MAX_STEPS}}."""
    placed, moved = [], {}
    for obj in sorted((o for o in parts if kind(o)), key=lambda o: o.name):
        mine, first, steps = flat_planes(obj), None, 0
        while True:
            over = [name for name, theirs in placed
                    if any(shared_samples(a, b) >= MIN_SAMPLES for a in mine for b in theirs)]
            first = first if first is not None else over
            if not over or steps == MAX_STEPS:
                break
            move(obj, -STEP)
            mine, steps = flat_planes(obj), steps + 1
        if steps:
            moved[obj.name] = {'mm': steps * STEP / MM, 'over': first, 'left': over or None}
        placed.append((obj.name, mine))
    return moved


def beam_caps(obj, low, high):
    """(bottom, top) of a beam: its largest horizontal plane within STEP of the lowest and of the highest point,
    or None. A modelled beam's caps are not exactly flat: BDCG box 3 (2026-12-07) had its bottom plane 0.056 mm
    above its lowest corner, past SAME_PLANE, so it was taken for no beam and box 14 crossing it never moved."""
    planes = flat_planes(obj, with_area=True)

    def cap(z):
        near = [(area, plane) for plane, area in planes if abs(plane[0] - z) <= STEP]
        return max(near, key=lambda n: n[0])[1] if near else None

    bottom, top = cap(low), cap(high)
    return (bottom, top) if bottom is not None and top is not None and bottom is not top else None


def separate_crossed_beams(parts):
    """Large-scene fallback: lower a simple beam where the two outer caps overlap."""
    by_axis = ([], [])
    for obj in parts:
        if not 0 < len(obj.data.polygons) <= 1024:
            continue
        # Mesh coordinates, not obj.bound_box: furn_lm moves a freshly prepared piece into place with
        # me.transform() after Blender has evaluated it, and bound_box keeps the old box until the next update.
        co = np.empty(len(obj.data.vertices) * 3, np.float64)
        obj.data.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        low, high = co.min(0), co.max(0)
        x, y, z = high - low
        if max(x, y) < 4 * max(min(x, y), z) or min(x, y, z) <= STEP:
            continue
        caps = beam_caps(obj, low[2], high[2])
        if caps is not None:
            by_axis[int(y > x)].append((obj, caps))

    moved = []
    for obj, caps in by_axis[0]:
        # Both outer caps must tie. A beam resting on another beam is a real contact.
        if any(all(shared_samples(a, b) >= MIN_SAMPLES for a, b in zip(caps, other))
               for _, other in by_axis[1]):
            move(obj, -STEP)
            moved.append(obj.name)
    return moved
