"""furn_lm keeps each corner's shading normal through the mesh clean-up.

1. Weld: a product whose EDGE_SPLIT modifier cut its 90-degree rims (custom normals from WEIGHTED_NORMAL) is welded
   as prepare_model / unwrap do. Blender stores custom normals relative to each vertex's smooth fan, so joining the
   cut seams turns them (BDCG 2026-12-04: table top wedges, trash-bin triangles, broken monitor reflections).
   keep_corner_normals / restore_corner_normals must give back the evaluated normals.
2. orient_open_side: a face turned to its open side shades that side, i.e. its kept corner normals turn with it,
   and a face that keeps its winding keeps its normals.
3. transform_mesh: a mirrored placement (BDCG computer desk, x scale -0.015) and a non-uniform scale must give each
   corner the normal-matrix image of its normal; plain Mesh.transform() + flip_normals() turned the mirrored desk's top
   (wedges in its reflection).

Run: blender -b --factory-startup --python-exit-code 1 --python tests/blender_weld_normals.py
"""
import ast
import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

PIPE = Path(__file__).resolve().parents[1] / 'pipeline'
tree = ast.parse((PIPE / 'furn_lm.py').read_text())
NAMES = {'keep_corner_normals', 'restore_corner_normals', 'orient_open_side', 'transform_mesh'}
CONSTS = {'CORNER_NORMAL_ATTR', 'BURIED_REACH'}
keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
        or (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in CONSTS for t in n.targets))]
assert len(keep) == len(NAMES) + len(CONSTS), [getattr(n, 'name', None) for n in keep]
ns = {'np': np, 'bpy': bpy, 'bmesh': bmesh, 'os': __import__('os')}
exec(compile(ast.Module(body=keep, type_ignores=[]), 'furn_lm', 'exec'), ns)
keep_corner_normals, restore_corner_normals = ns['keep_corner_normals'], ns['restore_corner_normals']
orient_open_side, ATTR = ns['orient_open_side'], ns['CORNER_NORMAL_ATTR']
transform_mesh = ns['transform_mesh']

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
scene = bpy.context.scene


def corners(me):
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get('vertex_index', lv)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    cn = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get('vector', cn)
    return co.reshape(-1, 3)[lv], cn.reshape(-1, 3)


def degrees(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))


def product():
    """Evaluated product as furn_lm reads it: 90-degree rims cut by EDGE_SPLIT, WEIGHTED_NORMAL custom normals."""
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=1, depth=0.6)
    src = bpy.context.object
    src.data.shade_smooth()
    es = src.modifiers.new('es', 'EDGE_SPLIT')
    es.split_angle = math.radians(60)
    wn = src.modifiers.new('wn', 'WEIGHTED_NORMAL')
    wn.mode, wn.weight, wn.keep_sharp = 'FACE_AREA_WITH_ANGLE', 50, True
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(src.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
    bpy.data.objects.remove(src, do_unlink=True)
    o = bpy.data.objects.new('piece', me)
    scene.collection.objects.link(o)
    return o


def weld(o, helpers):
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    if helpers:
        keep_corner_normals(o.data)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=1e-4)
    bpy.ops.object.mode_set(mode='OBJECT')
    if helpers:
        restore_corner_normals(o.data)


# 1. weld
results = {}
for helpers in (False, True):
    o = product()
    nv = len(o.data.vertices)
    p0, n0 = corners(o.data)
    weld(o, helpers)
    p1, n1 = corners(o.data)
    assert len(o.data.vertices) < nv, 'the cut rims were not welded'
    assert len(p1) == len(p0) and np.abs(p1 - p0).max() < 1e-5, 'corner order changed: compare by position instead'
    results[helpers] = float(degrees(n0, n1).max())
    assert ATTR not in o.data.attributes, f'{ATTR} left on the mesh'
    bpy.data.objects.remove(o, do_unlink=True)
print('WELD max corner normal change: plain', round(results[False], 2), 'kept', round(results[True], 3))
assert results[False] > 20, f'the plain weld no longer turns the rim normals ({results[False]:.1f} deg): test checks nothing'
assert results[True] < 0.5, f'kept normals moved {results[True]:.3f} deg through the weld'

# 2. orient_open_side: quad A faces a floor 5 cm below (front blocked, back open) -> reversed, normals turned;
#    quad B faces open space -> kept
floor = bpy.data.objects.new('floor', bpy.data.meshes.new('floor'))
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=4)
bmesh.ops.translate(bm, verts=bm.verts, vec=(0, 0, -2))
bm.to_mesh(floor.data)
bm.free()
scene.collection.objects.link(floor)
me = bpy.data.meshes.new('joined')
me.from_pydata([(-1, -1, .5), (1, -1, .5), (1, 1, .5), (-1, 1, .5), (19, -1, .5), (21, -1, .5), (21, 1, .5), (19, 1, .5)],
               [], [(0, 3, 2, 1), (4, 5, 6, 7)])        # A winds downwards, B upwards
me.update()
hi = bpy.data.objects.new('Furniture_High', me)
scene.collection.objects.link(hi)
tilt_a, tilt_b = np.array([.2, 0, -1.]), np.array([0, .2, 1.])
me.normals_split_custom_set([tilt_a] * 4 + [tilt_b] * 4)
keep_corner_normals(me)
flipped = orient_open_side(hi, scene)
restore_corner_normals(me)
fn = np.empty(6, np.float32)
me.polygons.foreach_get('normal', fn)
fn = fn.reshape(2, 3)
_, cn = corners(me)
assert flipped == 1 and fn[0, 2] > .99 and fn[1, 2] > .99, (flipped, fn)
err_a = degrees(cn[:4], np.tile(-tilt_a, (4, 1))).max()
err_b = degrees(cn[4:], np.tile(tilt_b, (4, 1))).max()
print('ORIENT flipped', flipped, 'turned face error', round(float(err_a), 3), 'kept face error', round(float(err_b), 3))
assert err_a < 0.5 and err_b < 0.5, (err_a, err_b)
assert ATTR not in me.attributes


# 3. transform_mesh
def tilted():
    """Welded sphere whose corners shade up to ~40 degrees off their face, each its own way (the BDCG desk: its
    corners sit 15-27 degrees off their faces; plain mirror + flip turned 22 % of them > 25 degrees)."""
    me = bpy.data.meshes.new('tilted')
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1)
    bm.to_mesh(me)
    bm.free()
    fn = np.empty(len(me.polygons) * 3, np.float32)
    me.polygons.foreach_get('normal', fn)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get('loop_total', lt)
    n = np.repeat(fn.reshape(-1, 3), lt, axis=0) + np.random.default_rng(1).normal(0, .35, (len(me.loops), 3))
    me.normals_split_custom_set((n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32))
    o = bpy.data.objects.new('tilted', me)
    scene.collection.objects.link(o)
    return o


def placed_error(M, helper):
    """Largest angle between each corner's normal after placing the product with M and normalize(inv(M)^T n)."""
    o = tilted()
    me = o.data
    p0, n0 = corners(me)
    m3 = np.array(M.to_3x3(), np.float64)
    want_p = p0 @ m3.T + np.array(M.translation)
    want_n = n0 @ np.linalg.inv(m3)
    if helper:
        transform_mesh(me, M)
    else:
        me.transform(M)
        if M.determinant() < 0:
            me.flip_normals()
    p1, n1 = corners(me)
    ls = np.empty(len(me.polygons), np.int32)
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get('loop_start', ls)
    me.polygons.foreach_get('loop_total', lt)
    match = np.empty(len(p1), np.int64)
    for a, t in zip(ls, lt):       # flip_normals reorders a face's corners: match them by position
        d = np.linalg.norm(p1[a:a + t, None] - want_p[None, a:a + t], axis=2)
        match[a:a + t] = a + d.argmin(1)
        assert d.min(1).max() < 1e-4, 'corner positions do not match the placed product'
    fn = np.empty(len(me.polygons) * 3, np.float32)
    me.polygons.foreach_get('normal', fn)
    outward = (np.repeat(fn.reshape(-1, 3), lt, axis=0) * want_n[match]).sum(1)
    assert (outward > 0).mean() > .95, 'the placed faces do not face outwards'
    assert ATTR not in me.attributes
    bpy.data.objects.remove(o, do_unlink=True)
    return float(degrees(n1, want_n[match]).max())


cases = {
    'mirror': Matrix.LocRotScale((3, 1, 0), Matrix.Rotation(.7, 3, 'Z'), (-1.5, 1.5, 1.5)),
    'stretch': Matrix.LocRotScale((0, 0, 0), Matrix.Rotation(.3, 3, 'X'), (1, 1, 3)),
}
for name, M in cases.items():
    plain, kept = placed_error(M, False), placed_error(M, True)
    print('PLACE', name, 'plain', round(plain, 2), 'kept', round(kept, 3))
    assert kept < 0.5, f'{name}: transform_mesh moved the normals {kept:.3f} deg'
assert placed_error(cases['mirror'], False) > 20, 'plain mirrored transform no longer turns normals: test checks nothing'
turn = Matrix.LocRotScale((1, 2, 3), Matrix.Rotation(1.1, 3, 'Y'), (2, 2, 2))
assert placed_error(turn, True) < 0.5 and placed_error(turn, False) < 0.5
print('OK blender_weld_normals')
