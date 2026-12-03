"""orient_probe._copy inside source_arrays() must build the same mesh as a copy that reads the source itself.

Run: blender -b --factory-startup --python-exit-code 1 --python tests/blender_orient_copy.py
"""
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import orient_probe  # noqa: E402

UV = 'SimpleBake'


def source_mesh():
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24)
    me = bpy.context.object.data
    me.uv_layers.new(name=UV)
    rng = np.random.default_rng(7)
    nf, nl, nv = len(me.polygons), len(me.loops), len(me.vertices)
    me.polygons.foreach_set('use_smooth', np.arange(nf) % 3 == 0)
    for name in ('wood', 'glass'):
        me.materials.append(bpy.data.materials.new(name))
    me.polygons.foreach_set('material_index', (np.arange(nf) % 2).astype(np.int32))
    me.attributes.new('lm_piece', 'INT', 'FACE').data.foreach_set('value', (np.arange(nf) // 7).astype(np.int32))
    me.attributes.new('col', 'FLOAT_COLOR', 'CORNER').data.foreach_set('color', rng.random(nl * 4).astype(np.float32))
    me.attributes.new('w', 'FLOAT', 'POINT').data.foreach_set('value', rng.random(nv).astype(np.float32))
    me.normals_split_custom_set_from_vertices(rng.random((nv, 3)).astype(np.float32))
    me.update()
    return me


def layers(me):
    out = {'materials': [m.name for m in me.materials]}
    for key, coll, field, width, dt in (
            ('co', me.vertices, 'co', 3, np.float32), ('vertex_index', me.loops, 'vertex_index', 1, np.int32),
            ('loop_start', me.polygons, 'loop_start', 1, np.int32),
            ('material_index', me.polygons, 'material_index', 1, np.int32),
            ('use_smooth', me.polygons, 'use_smooth', 1, bool), ('corner_normals', me.corner_normals, 'vector', 3, np.float32)):
        buf = np.empty(len(coll) * width, dt)
        coll.foreach_get(field, buf)
        out[key] = buf
    for layer in me.uv_layers:
        buf = np.empty(len(me.loops) * 2, np.float32)
        layer.data.foreach_get('uv', buf)
        out['uv:' + layer.name] = buf
    for name, field, width, dt in (('lm_piece', 'value', 1, np.int32), ('col', 'color', 4, np.float32),
                                   ('w', 'value', 1, np.float32)):
        a = me.attributes.get(name)
        if a is not None:
            buf = np.empty(len(a.data) * width, dt)
            a.data.foreach_get(field, buf)
            out['attr:' + name] = buf
    return out


def main():
    me = source_mesh()
    nf = len(me.polygons)
    picks = [np.sort(np.random.default_rng(1).choice(nf, 400, replace=False)), np.arange(0, nf, 3), np.arange(nf)]
    cases = [(sel, back, attrs) for sel in picks for back in (False, True) for attrs in (False, True)]
    plain = [layers(orient_probe._copy(me, sel, UV, 'plain', back, attrs)) for sel, back, attrs in cases]
    with orient_probe.source_arrays(me):
        held = [layers(orient_probe._copy(me, sel, UV, 'held', back, attrs)) for sel, back, attrs in cases]
        assert orient_probe._SOURCE[me.as_pointer()], 'source_arrays kept no layers'
    assert me.as_pointer() not in orient_probe._SOURCE, 'source_arrays did not drop its layers'
    bad = [(i, key) for i, (a, b) in enumerate(zip(plain, held)) for key in a
           if (a[key] != b[key] if key == 'materials' else not np.array_equal(a[key], b[key]))]
    assert not bad, f'copies differ: {bad}'
    print('ORIENT_COPY_OK', len(cases), 'copies', flush=True)


main()
