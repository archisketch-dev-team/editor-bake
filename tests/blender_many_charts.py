"""auto_chart packs a model with more charts than its pixel margin leaves room for (prod 2026-12-23, product-lod.dlq).

1. Catalog model (EB_UV_NOMINAL_TEX=1), 10,000 loose quads on a nominal 1024 px: Blender packs, quickly, inside 0-1 and
   with a useful share of the square filled. The old margin left 3% or an endless UVPackmaster search.
2. The same through repack() (a copied UV0).
3. A model with few charts takes the packer it always had, with its margin untouched.
4. grow_charts gives the same charts as its first, slow version (bumpy surface, flipped faces, an edge of three faces).
5. Fitting the layout into 0-1 reads the UVs as a stream (lists of all corners: 2.5 GiB more on 5.8M triangles).

Run: blender -b --factory-startup --python-exit-code 1 --python tests/blender_many_charts.py
"""
import math
import os
import sys
import time
import tracemalloc
from collections import deque
from pathlib import Path

import bmesh
import bpy
import numpy as np

os.environ['EB_UV_NOMINAL_TEX'] = '1'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import auto_chart  # noqa: E402

UV = 'ArchiFurnitureUV'


def loose_quads(n):
    """n separate quads of slightly different size: n charts."""
    size = 0.6 + 0.4 * np.random.default_rng(1).random(n)
    x, y = np.arange(n) % 100, np.arange(n) // 100
    corner = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    co = np.zeros((n, 4, 3))
    co[:, :, :2] = np.stack([x, y], 1)[:, None] + corner[None] * size[:, None, None]
    me = bpy.data.meshes.new('quads')
    me.from_pydata(co.reshape(-1, 3).tolist(), [], np.arange(n * 4).reshape(-1, 4).tolist())
    me.uv_layers.new(name=UV)
    obj = bpy.data.objects.new('quads', me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


assert auto_chart.margin_tex(4096, 1024, 2) == 1024
assert auto_chart.margin_tex(55850, 1024, 2) == 3782
assert auto_chart.margin_tex(0, 1024, 2) == 1024

many = loose_quads(10000)
for name, make in (('unwrap', auto_chart.unwrap), ('repack', auto_chart.repack)):
    t = time.time()
    info = make(many, UV, 1024, margin_px=2)
    took, fill = time.time() - t, auto_chart.uv_fill(many.data, UV)
    print(name, info, f'{took:.1f}s fill {fill:.3f}')
    assert info['packer'].startswith('blender (many charts)'), info
    assert auto_chart.inside_unit_object(many, UV, tol=1e-4)
    assert fill > 0.35, fill
    assert took < 30, took

uv = np.empty(len(many.data.loops) * 2, np.float32)
many.data.uv_layers[UV].data.foreach_get('uv', uv)
many.data.uv_layers[UV].data.foreach_set('uv', uv * 1.01)     # a little out of the square
bpy.ops.object.mode_set(mode='EDIT')
tracemalloc.start()
fitted = auto_chart._fit_unit(many, UV)
per_corner = tracemalloc.get_traced_memory()[1] / len(many.data.loops)
tracemalloc.stop()
bpy.ops.object.mode_set(mode='OBJECT')
print(f'fit {fitted} {per_corner:.0f} bytes a corner')
assert fitted and auto_chart.inside_unit_object(many, UV, tol=1e-6)
assert per_corner < 100, per_corner

few = loose_quads(100)
info = auto_chart.unwrap(few, UV, 1024, margin_px=2)
assert 'many charts' not in info['packer'] and info['charts'] == 100, info
auto_chart.NOMINAL_TEX = False      # a bake: the margin is kept whatever the chart count
auto_chart._blender_pack = lambda tex, margin, shape='CONCAVE': seen.append((tex, margin))
auto_chart._enable_uvpm = lambda: (_ for _ in ()).throw(RuntimeError('test: no engine'))
seen = []
auto_chart.unwrap(many, UV, 1024, margin_px=2)
assert seen == [(1024, 2)], seen


def slow_charts(bm):
    """grow_charts as it was until 2026-12-23."""
    nrm = np.array([f.normal for f in bm.faces], np.float64)
    area = np.array([f.calc_area() for f in bm.faces])
    chart, c = -np.ones(len(nrm), np.int64), 0
    cos_c, cos_k = math.cos(auto_chart.CHART_ANGLE), math.cos(auto_chart.CREASE_ANGLE)
    for seed in np.argsort(-area):
        if chart[seed] >= 0:
            continue
        chart[seed], acc, q = c, nrm[seed] * area[seed], deque([seed])
        while q:
            i = q.popleft()
            f, mean = bm.faces[i], acc / (np.linalg.norm(acc) + 1e-12)
            for e in f.edges:
                if len(e.link_faces) != 2:
                    continue
                j = (e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]).index
                if chart[j] < 0 and abs(nrm[j] @ mean) > cos_c and abs(nrm[j] @ nrm[i]) > cos_k:
                    chart[j], acc = c, acc + nrm[j] * area[j] * (1.0 if nrm[j] @ mean >= 0 else -1.0)
                    q.append(j)
        c += 1
    return chart, c


bm = bmesh.new()
bmesh.ops.create_icosphere(bm, subdivisions=6, radius=1)
rng = np.random.default_rng(2)
for v in bm.verts:
    v.co *= 1 + 0.02 * rng.random()
bm.faces.ensure_lookup_table()
bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in rng.choice(len(bm.faces), 500, replace=False)])
bm.faces.ensure_lookup_table()
edge = bm.faces[0].edges[0]
bm.faces.new([*edge.verts, bm.verts.new((2, 2, 2))])
bm.normal_update()
bm.faces.index_update()
bm.faces.ensure_lookup_table()
want, got = slow_charts(bm), auto_chart.grow_charts(bm)
print('charts', want[1], got[1], 'faces', len(bm.faces))
assert want[1] == got[1] > 50 and (want[0] == got[0]).all()
print('MANY CHARTS OK')
