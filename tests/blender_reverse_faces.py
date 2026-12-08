"""orient_parts.reverse_faces: turns the chosen faces like bmesh.ops.reverse_faces, corner attributes (UV, colour, ids) move with
their corners, and the faces not chosen stay untouched.

Run: blender -b --factory-startup --python-exit-code 1 --python tests/blender_reverse_faces.py
"""
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import orient_parts  # noqa: E402


def source():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16)     # quads plus triangle fans at the poles
    me = bpy.context.object.data
    rng = np.random.default_rng(3)
    nl = len(me.loops)
    me.uv_layers.new(name='UVa').data.foreach_set('uv', rng.random(nl * 2).astype(np.float32))
    me.attributes.new('cid', 'INT', 'CORNER').data.foreach_set('value', np.arange(nl, dtype=np.int32))
    me.attributes.new('col', 'FLOAT_COLOR', 'CORNER').data.foreach_set('color', rng.random(nl * 4).astype(np.float32))
    me.update()
    return me


def snapshot(me):
    out = {}
    nl = len(me.loops)
    for name, coll, field, w, dt in (('vert', me.loops, 'vertex_index', 1, np.int32), ('edge', me.loops, 'edge_index', 1, np.int32),
                                     ('uv', me.uv_layers['UVa'].data, 'uv', 2, np.float32),
                                     ('cid', me.attributes['cid'].data, 'value', 1, np.int32),
                                     ('col', me.attributes['col'].data, 'color', 4, np.float32)):
        a = np.empty(nl * w, dt)
        coll.foreach_get(field, a)
        out[name] = a
    return out


me = source()
faces = np.flatnonzero(np.arange(len(me.polygons)) % 3 == 0)
before = snapshot(me)
ref = me.copy()
bm = bmesh.new()
bm.from_mesh(ref)
bm.faces.ensure_lookup_table()
bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in faces])
bm.to_mesh(ref)
bm.free()
orient_parts.reverse_faces(me, faces)
after = snapshot(me)
want = snapshot(ref)
ls = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', ls)
lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', lt)
turned = np.zeros(len(me.loops), bool)
for f in faces:
    turned[ls[f]:ls[f] + lt[f]] = True
for k in ('vert', 'uv', 'cid', 'col'):
    w = len(after[k]) // len(me.loops)
    assert np.array_equal(after[k].reshape(-1, w)[~turned], before[k].reshape(-1, w)[~turned]), f'{k}: untouched corners changed'
    assert not np.array_equal(after[k].reshape(-1, w)[turned], before[k].reshape(-1, w)[turned]), f'{k}: nothing moved'
    assert np.array_equal(after[k], want[k]), f'{k}: differs from bmesh.ops.reverse_faces'
orient_parts.reverse_faces(me, [])                   # nothing to turn: no change
assert all(np.array_equal(snapshot(me)[k], after[k]) for k in after)
print('OK reverse_faces')
