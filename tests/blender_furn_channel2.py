"""furn_lm.lightmap_uv takes the model's channel 2 (TEXCOORD_1) by position, not by name.

The upload (render-package-fast modeling/bake/uvs.py) writes channel 2 as 'ArchiFurnitureUV'; after a glTF export and
import it is 'UVMap.001'. The bake looked for a layer named 'UV2_Lightmap' that nothing writes, so a clean channel 2
was never used and the model was unwrapped again. Older uploads carry a plain copy of channel 1 there (all 8 models of
YxXHHCIEC73E96173EF4CA2, 2026-12-07), which is no lightmap UV of its own: channel 1 decides as before.

1. clean channel 2, overlapping channel 1 -> 'channel2'
2. channel 2 = copy of an overlapping channel 1 -> not 'channel2' (re-unwrapped as before)
3. overlapping channel 2, clean channel 1 -> 'own' (channel 1 copy, as before)
4. a single UV layer -> 'own' as before; force=True never takes channel 2

Run: blender -b --factory-startup --python-exit-code 1 --python tests/blender_furn_channel2.py
"""
import ast
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np

PIPE = Path(__file__).resolve().parents[1] / 'pipeline'
sys.path.insert(0, str(PIPE))
import auto_chart  # noqa: E402

tree = ast.parse((PIPE / 'furn_lm.py').read_text())
NAMES = {'lightmap_uv', 'second_channel', 'render_uv_check', 'uv2_usable', '_uv_fill', '_model_side', 'reveal',
         '_grow_small_islands', '_pack_active'}
CONSTS = {'AUTO_CHART', 'GAP_PX', 'MAX_UV2_DEGENERATE', 'MIN_ISLAND_PX', 'MIN_TEXELS_PER_FACE', 'MIN_UV2_FILL',
          'MODEL_UV', 'PACK_SHAPE', 'PX_PER_CM', 'TILE', 'UNIT_CM', 'UV'}
keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
        or (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in CONSTS for t in n.targets))]
found = {getattr(n, 'name', None) or n.targets[0].id for n in keep}
assert found == NAMES | CONSTS, sorted((NAMES | CONSTS) - found)
ns = {'np': np, 'bpy': bpy, 'bmesh': bmesh, 'os': os, 'math': math, 'auto_chart': auto_chart}
exec(compile(ast.Module(body=keep, type_ignores=[]), 'furn_lm', 'exec'), ns)
lightmap_uv = ns['lightmap_uv']


def grid(name, layers):
    """8 x 8 quads on a 1 m plane; layers: list of (layer name, 'tiled' | 'unique' | 'copy0')."""
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=8, y_segments=8, size=5.0)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(o)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get('vertex_index', lv)
    p = co.reshape(-1, 3)[lv][:, :2]
    unique = (p - p.min(0)) / (p.max(0) - p.min(0)) * 0.9 + 0.05            # one island over the square
    cell = (p - p.min(0)) / (p.max(0) - p.min(0)) * 8
    lo = np.floor(cell.reshape(-1, 4, 2).min(1)).repeat(4, 0)
    tiled = cell - lo                                                           # every quad on the same 0-1 square
    first = None
    for lname, kind in layers:
        uv = {'tiled': tiled, 'unique': unique}.get(kind, first)
        layer = me.uv_layers.new(name=lname)
        layer.data.foreach_set('uv', uv.astype(np.float32).ravel())
        first = uv if first is None else first
    me.uv_layers[0].active_render = True
    return o


def run(o, **kw):
    fill, how, check = lightmap_uv(o, **kw)
    assert 'SimpleBake' in o.data.uv_layers, how
    return how


fails = []
cases = [
    ('clean channel 2', [('UVMap', 'tiled'), ('UVMap.001', 'unique')], {}, lambda h: h == 'channel2'),
    ('legacy copy of channel 1', [('UVMap', 'tiled'), ('UVMap.001', 'copy0')], {}, lambda h: h != 'channel2'),
    ('overlapping channel 2', [('UVMap', 'unique'), ('UVMap.001', 'tiled')], {}, lambda h: h == 'own'),
    ('one layer', [('UVMap', 'unique')], {}, lambda h: h == 'own'),
    ('force', [('UVMap', 'tiled'), ('UVMap.001', 'unique')], {'force': True}, lambda h: h != 'channel2'),
    ('upload name', [('UVMap', 'tiled'), ('ArchiFurnitureUV', 'unique')], {}, lambda h: h == 'channel2'),
]
for label, layers, kw, ok in cases:
    how = run(grid(label.replace(' ', '_'), layers), **kw)
    print(f'{label}: {how}', flush=True)
    if not ok(how):
        fails.append(f'{label}: {how}')
if fails:
    print('FAIL', fails, flush=True)
    sys.exit(5)
print('OK channel 2 taken by position', flush=True)
