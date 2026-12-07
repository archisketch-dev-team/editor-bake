"""ceiling_ties.separate: ceiling parts that share a plane and area move apart, others stay; and the bake
reason for it: two coincident downward faces each bake black where the other catches their rays, and after
separate() the lower face bakes lit.

Run: blender -b --factory-startup --python-exit-code 1 --python tests/blender_ceiling_ties.py
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import ceiling_ties  # noqa: E402

MM, STEP = ceiling_ties.MM, ceiling_ties.STEP
CEIL = 31.497   # an edited ceiling bottom (3.1497 m), scene units of 0.1 m


def kind(obj):
    return int(obj.name.startswith('roof'))


def slab(name, x0, y0, x1, y1, z0=CEIL, z1=CEIL + 4.506):
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.object
    obj.name = name
    for v in obj.data.vertices:
        v.co.x = x0 if v.co.x < 0 else x1
        v.co.y = y0 if v.co.y < 0 else y1
        v.co.z = z0 if v.co.z < 0 else z1
    return obj


def plane(name, x0, y0, x1, y1, z, down=True):
    bpy.ops.mesh.primitive_plane_add()
    obj = bpy.context.object
    obj.name = name
    for v in obj.data.vertices:
        v.co.x = x0 if v.co.x < 0 else x1
        v.co.y = y0 if v.co.y < 0 else y1
        v.co.z = z
    if down:
        obj.data.flip_normals()
    return obj


def zmin(obj):
    return min(v.co.z for v in obj.data.vertices)


def clear():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)


def test_separate():
    clear()
    a = slab('roof-a', 0, 0, 40, 30)
    b = slab('roof-b', 20, 0, 60, 30)            # 20 x 30 units shared with a: one step down
    c = slab('roof-c', 0, 30, 40, 50)            # shares only an edge with a: stays
    d = slab('roof-d', 30, 10, 50, 20)           # inside a and b: two steps down
    e = plane('roof_room', 0, 0, 40, 30, CEIL + 0.3 * MM)   # flat ceiling 0.3 mm above (planner order): stays
    f = slab('roof-f', 70, 0, 90, 30)            # alone
    wall = slab('edge_w', 0, -1, 40, 0, 0, CEIL)  # not a ceiling, never moved
    moved = ceiling_ties.separate([a, b, c, d, e, f, wall], kind)
    print('moved', moved)
    assert set(moved) == {'roof-b', 'roof-d'}, moved
    assert moved['roof-b']['over'] == ['roof-a'] and moved['roof-b']['mm'] == 1.0, moved
    assert moved['roof-d']['mm'] == 2.0 and moved['roof-d']['left'] is None, moved
    for o, want in ((a, CEIL), (c, CEIL), (f, CEIL), (b, CEIL - STEP), (d, CEIL - 2 * STEP)):
        assert abs(zmin(o) - want) < 1e-5, (o.name, zmin(o), want)
    assert abs(zmin(e) - (CEIL + 0.3 * MM)) < 1e-5
    assert abs(zmin(wall)) < 1e-5
    # no ceiling shares a plane and area any more
    planes = {o.name: ceiling_ties.flat_planes(o) for o in (a, b, c, d, e, f)}
    names = sorted(planes)
    for i, n in enumerate(names):
        for m in names[i + 1:]:
            assert not any(ceiling_ties.shared_samples(p, q) >= ceiling_ties.MIN_SAMPLES
                           for p in planes[n] for q in planes[m]), (n, m)


def test_crossed_beams():
    clear()
    a = slab('beam-y', 0, -20, 9, 70)
    b = slab('beam-x', -40, 0, 50, 9)
    edge = slab('edge-x', -90, 9, 0, 18)
    above = slab('above-x', -30, 18, 60, 27, CEIL + 4.506, CEIL + 9.012)
    parallel = slab('parallel-x', 10, 0, 110, 9)
    assert ceiling_ties.separate_crossed_beams([a, b, edge, above, parallel]) == ['beam-x']
    assert abs(zmin(b) - (CEIL - STEP)) < 1e-5
    for obj in (a, edge, parallel):
        assert abs(zmin(obj) - CEIL) < 1e-5, obj.name
    assert abs(zmin(above) - (CEIL + 4.506)) < 1e-5
    a_caps = ceiling_ties.flat_planes(a)
    b_caps = ceiling_ties.flat_planes(b)
    assert all(ceiling_ties.shared_samples(p, q) == 0 for p, q in zip(a_caps, b_caps))


def test_crossed_beams_moved_into_place():
    """furn_lm makes a fresh piece in its own space, Blender evaluates it, then me.transform() moves it into place:
    obj.bound_box keeps the old box until the next depsgraph update, so the beams must be measured from the mesh."""
    clear()
    beams = [slab(name, -45, -4.5, 45, 4.5, 0, 4.506) for name in ('beam-y', 'beam-x')]
    bpy.context.view_layer.update()
    beams[0].data.transform(Matrix.Translation((4.5, 25, CEIL)) @ Matrix.Rotation(math.pi / 2, 4, 'Z'))
    beams[1].data.transform(Matrix.Translation((5, 4.5, CEIL)))
    for obj in beams:
        obj.data.update()
    assert ceiling_ties.separate_crossed_beams(beams) == ['beam-x']
    assert abs(zmin(beams[1]) - (CEIL - STEP)) < 1e-5


def strip_beam(name, x0, y0, x1, y1, offsets_mm):
    """A beam whose bottom is strips along y at CEIL + offset (mm). They chain into one plane (SAME_PLANE apart)
    whose mean height is above the lowest corner, like BDCG box 3's bottom (0.056 mm, 2026-12-07)."""
    z0, z1 = CEIL, CEIL + 4.506
    verts, faces = [], []
    for i, off in enumerate(offsets_mm):
        ya, yb = y0 + (y1 - y0) * i / len(offsets_mm), y0 + (y1 - y0) * (i + 1) / len(offsets_mm)
        k = len(verts)
        verts += [(x0, ya, z0 + off * MM), (x1, ya, z0 + off * MM), (x1, yb, z0 + off * MM), (x0, yb, z0 + off * MM)]
        faces.append((k, k + 3, k + 2, k + 1))
    top = len(verts)
    verts += [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces.append((top, top + 1, top + 2, top + 3))
    low = len(verts)
    verts += [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]
    faces += [(low + a, low + b, top + b, top + a) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def test_crossed_beams_uneven_cap():
    clear()
    a = strip_beam('beam-y', 0, -20, 9, 70, (-0.04, 0.0, 0.04, 0.08))
    b = slab('beam-x', -40, 0, 50, 9)
    assert ceiling_ties.separate_crossed_beams([a, b]) == ['beam-x']
    assert abs(zmin(b) - (CEIL - STEP)) < 1e-5


def test_crossed_beams_stepped_cap():
    """The part of beam-y's bottom under the crossing is 0.8 mm below its wider rest: still a tie."""
    clear()
    a = strip_beam('beam-y', 0, -20, 9, 70, (0.0, 0.8, 0.8))
    b = slab('beam-x', -40, 0, 50, 9)
    assert ceiling_ties.separate_crossed_beams([a, b]) == ['beam-x']
    assert abs(zmin(b) - (CEIL - STEP)) < 1e-5


def bake_dark(obj, res=48):
    """Share of the overlap texels (u > 0.5 for 'a', u < 0.5 for 'b') that bake dark (diffuse light, no colour)."""
    img = bpy.data.images.new(obj.name + '_lm', res, res, float_buffer=True)
    mat = bpy.data.materials.new(obj.name)
    node = mat.node_tree.nodes.new('ShaderNodeTexImage')
    node.image = img
    mat.node_tree.nodes.active = node
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type='DIFFUSE', pass_filter={'DIRECT', 'INDIRECT'}, margin=0)
    px = np.array(img.pixels[:], np.float32).reshape(res, res, 4)[..., 0]
    half = px[:, res // 2 + 2:] if obj.name.endswith('a') else px[:, :res // 2 - 2]
    lit = np.median(px[:, :res // 2 - 2] if obj.name.endswith('a') else px[:, res // 2 + 2:])
    return float((half < 0.25 * lit).mean())


def test_bake():
    clear()
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 16
    scene.world = scene.world or bpy.data.worlds.new('w')
    scene.world.color = (0, 0, 0)
    plane('floor', -10, -10, 30, 20, 0, down=False)
    bpy.ops.object.light_add(type='POINT', location=(10, 5, 15))
    bpy.context.object.data.energy = 200000
    a = plane('roof-a', 0, 0, 10, 10, CEIL)        # shares x 5..10 with b
    b = plane('roof-b', 5, 0, 15, 10, CEIL)
    before = (bake_dark(a), bake_dark(b))
    moved = ceiling_ties.separate([a, b], kind)
    after = (bake_dark(a), bake_dark(b))
    print('dark share of the shared half: before', before, 'after', after, moved)
    assert max(before) > 0.2, before            # coincident: at least one bakes black over the shared area
    assert after[1] < 0.02, after               # moved down: the lower face (seen from the room) bakes lit


test_separate()
test_crossed_beams()
test_crossed_beams_moved_into_place()
test_crossed_beams_uneven_cap()
test_crossed_beams_stepped_cap()
test_bake()
print('blender_ceiling_ties OK')
