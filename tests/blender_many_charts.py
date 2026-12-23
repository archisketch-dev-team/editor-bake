"""auto_chart packs a model with more charts than its pixel margin leaves room for (prod 2026-12-23, product-lod.dlq).

1. Catalog model (EB_UV_NOMINAL_TEX=1), 10,000 loose quads on a nominal 1024 px: Blender packs, quickly, inside 0-1 and
   with a useful share of the square filled. The old margin left 3% or an endless UVPackmaster search.
2. The same through repack() (a copied UV0).
3. A model with few charts takes the packer it always had, with its margin untouched.

Run: blender -b --factory-startup --python-exit-code 1 --python tests/blender_many_charts.py
"""
import os
import sys
import time
from pathlib import Path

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

few = loose_quads(100)
info = auto_chart.unwrap(few, UV, 1024, margin_px=2)
assert 'many charts' not in info['packer'] and info['charts'] == 100, info
auto_chart.NOMINAL_TEX = False      # a bake: the margin is kept whatever the chart count
auto_chart._blender_pack = lambda tex, margin: seen.append((tex, margin))
auto_chart._enable_uvpm = lambda: (_ for _ in ()).throw(RuntimeError('test: no engine'))
seen = []
auto_chart.unwrap(many, UV, 1024, margin_px=2)
assert seen == [(1024, 2)], seen
print('MANY CHARTS OK')
