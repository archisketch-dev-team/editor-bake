"""furn_lm.lightmap_uv takes the model's channel 2 (TEXCOORD_1) by position, not by name.

The upload (render-package-fast modeling/bake/uvs.py) writes channel 2 as 'ArchiFurnitureUV'; after a glTF export and
import it is 'UVMap.001'. The bake looked for a layer named 'UV2_Lightmap' that nothing writes, so a clean channel 2
was never used and the model was unwrapped again. Older uploads carry a plain copy of channel 1 there (all 8 models of
YxXHHCIEC73E96173EF4CA2, 2026-12-07), which is no lightmap UV of its own: channel 1 decides as before.

1. clean channel 2, overlapping channel 1 -> 'channel2'
2. channel 2 = copy of an overlapping channel 1 -> not 'channel2' (re-unwrapped as before)
3. overlapping channel 2, clean channel 1 -> 'own' (channel 1 copy, as before)
4. a single UV layer -> 'own' as before; force=True never takes channel 2
5. (Codex review) a channel 2 squeezed along one axis, a render UV in second or last place (8 layers): channel 1 is
   used, no layer overflow, object mode afterwards
6. channel 2 is used as the upload packed it: the packer is not called. A packer error on the channel 1 copy
   falls back to the re-unwrap, object mode afterwards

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
NAMES = {'lightmap_uv', 'uv_channels', 'render_uv_check', 'uv2_usable', '_uv_fill', '_model_side', 'reveal',
         '_grow_small_islands', '_pack_active', 'uv_aniso_share'}
CONSTS = {'AUTO_CHART', 'GAP_PX', 'MAX_UV2_DEGENERATE', 'MIN_ISLAND_PX', 'MIN_TEXELS_PER_FACE', 'MIN_UV2_FILL',
          'MODEL_UV', 'PACK_SHAPE', 'PX_PER_CM', 'TILE', 'UNIT_CM', 'UV', 'ANISO_RATIO', 'ANISO_MAX'}
keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in NAMES)
        or (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) in CONSTS for t in n.targets))]
found = {getattr(n, 'name', None) or n.targets[0].id for n in keep}
assert found == NAMES | CONSTS, sorted((NAMES | CONSTS) - found)
class Packer:
    """auto_chart with a repack that can be made to fail once (after entering edit mode, as a packer error would)."""
    fail = False
    calls = 0

    def __getattr__(self, name):
        return getattr(auto_chart, name)

    def repack(self, obj, *a, **kw):
        Packer.calls += 1
        if Packer.fail:
            Packer.fail = False
            bpy.ops.object.mode_set(mode='EDIT')
            raise RuntimeError('packer failed')
        return auto_chart.repack(obj, *a, **kw)


ns = {'np': np, 'bpy': bpy, 'bmesh': bmesh, 'os': os, 'math': math, 'auto_chart': Packer()}
exec(compile(ast.Module(body=keep, type_ignores=[]), 'furn_lm', 'exec'), ns)
lightmap_uv = ns['lightmap_uv']


def grid(name, layers):
    """8 x 8 quads on a 1 m plane; layers: list of (layer name, 'tiled' | 'unique' | 'squeezed' | 'copy0').
    The first layer is the render UV unless a name ends with '*'."""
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
    squeezed = unique * (1 / 7.7, 1) + (0.4, 0)                                 # one axis 7.7x shorter
    first, render = None, 0
    for i, (lname, kind) in enumerate(layers):
        uv = {'tiled': tiled, 'unique': unique, 'squeezed': squeezed}.get(kind, first)
        if lname.endswith('*'):
            lname, render = lname[:-1], i
        layer = me.uv_layers.new(name=lname)
        layer.data.foreach_set('uv', uv.astype(np.float32).ravel())
        first = uv if first is None else first
    me.uv_layers[render].active_render = True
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
    # Codex review 2026-12-07
    ('squeezed channel 2', [('UVMap', 'unique'), ('UVMap.001', 'squeezed')], {}, lambda h: h == 'own'),
    ('render UV second', [('UVMap', 'unique'), ('UVMap.001*', 'tiled')], {}, lambda h: h == 'own'),
    ('render UV last of 8', [('UVMap', 'tiled'), ('UVMap.001', 'unique')] + [(f'extra{i}', 'tiled') for i in range(5)]
     + [('render*', 'tiled')], {}, lambda h: h == 'channel2'),
    ('channel 2 not repacked', [('UVMap', 'tiled'), ('UVMap.001', 'unique')], {'no_pack': True}, lambda h: h == 'channel2'),
    ('channel 1 repacked', [('UVMap', 'unique')], {'pack': True}, lambda h: h == 'own'),
    ('packer error on channel 1 copy', [('UVMap', 'unique')], {'fail': True}, lambda h: h == 'reunwrap'),
]
for label, layers, kw, ok in cases:
    Packer.fail = kw.pop('fail', False)
    no_pack, pack = kw.pop('no_pack', False), kw.pop('pack', False)
    Packer.calls = 0
    o = grid(label.replace(' ', '_'), layers)
    how = run(o, **kw)
    if no_pack:
        assert Packer.calls == 0, (label, Packer.calls)
    if pack:
        assert Packer.calls == 1, (label, Packer.calls)
    assert o.mode == 'OBJECT', (label, o.mode)
    render = [l.name for l in o.data.uv_layers if l.active_render]
    assert len(render) == 1 and render[0] != 'SimpleBake', (label, render)
    print(f'{label}: {how}', flush=True)
    if not ok(how):
        fails.append(f'{label}: {how}')
if fails:
    print('FAIL', fails, flush=True)
    sys.exit(5)
print('OK channel 2 taken by position', flush=True)
