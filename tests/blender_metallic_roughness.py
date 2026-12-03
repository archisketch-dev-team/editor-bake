"""Separate roughness / metallic inputs of a furniture material reach the web: color_eval.metallic_roughness packs
them into the viewer's data texture (G rough, B metal) channel by channel, constants stay constants, and an input
the evaluator cannot follow falls back in furn_web.high_material to rough 0.5 / metal 0 instead of the linked
socket's unused default (0 = a mirror; 4 BDCG materials, 2026-12-04).

Run: blender -b --factory-startup --python-exit-code 1 --python tests/blender_metallic_roughness.py
"""
import ast
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

PIPE = Path(__file__).resolve().parents[1] / 'pipeline'
sys.path.insert(0, str(PIPE))
import color_eval  # noqa: E402

W, H = 16, 8
rng = np.random.default_rng(3)
src = rng.random((H, W, 4)).astype(np.float32)
src[..., 3] = 1
img = bpy.data.images.new('rm_src', W, H, alpha=True)
img.colorspace_settings.name = 'Non-Color'
img.pixels.foreach_set(src.ravel())
img.pack()                     # packed PNG like every furniture texture (a generated image copies as blank)
src = np.empty(W * H * 4, np.float32)
img.pixels.foreach_get(src)    # the 8-bit values the evaluator reads
src = src.reshape(H, W, 4)


def material(extension='REPEAT', rough_default=None):
    mat = bpy.data.materials.new('rm')
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image, tex.extension = img, extension
    sep = nt.nodes.new('ShaderNodeSeparateColor')
    nt.links.new(tex.outputs['Color'], sep.inputs[0])
    nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
    nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])
    if rough_default is not None:
        bsdf.inputs['Roughness'].default_value = rough_default
    return mat, bsdf


# 1. texture channels -> packed texture, same pixels
mat, bsdf = material()
rough, metal, out, mapping = color_eval.metallic_roughness(bsdf.inputs['Roughness'], bsdf.inputs['Metallic'], 'rm', 1024)
assert out is not None and tuple(out.size) == (W, H), out and out.size[:]
px = np.empty(W * H * 4, np.float32)
out.pixels.foreach_get(px)
px = px.reshape(H, W, 4)
err = np.abs(px[..., 1:3] - src[..., 1:3]).max()
assert err < 1e-5, err
assert (rough, metal) == (.5, 0.) and mapping is None, (rough, metal, mapping)

# 2. constants only -> constants, no texture
mat2 = bpy.data.materials.new('rm_const')
mat2.use_nodes = True
b2 = next(n for n in mat2.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
val = mat2.node_tree.nodes.new('ShaderNodeValue')
val.outputs[0].default_value = 0.83
mat2.node_tree.links.new(val.outputs[0], b2.inputs['Roughness'])
b2.inputs['Metallic'].default_value = 0.25
r2, m2, out2, _ = color_eval.metallic_roughness(b2.inputs['Roughness'], b2.inputs['Metallic'], 'rm_const', 1024)
assert out2 is None and math.isclose(r2, 0.83, abs_tol=1e-6) and math.isclose(m2, 0.25, abs_tol=1e-6), (r2, m2, out2)

# 3. furn_web.high_material: an input color_eval cannot follow (EXTEND) is rough 0.5, not the socket default 0
tree = ast.parse((PIPE / 'furn_web.py').read_text())
keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in
                                 {'source_image', 'save_tex', 'value', 'vertex_alpha_is_one', 'alpha_product', 'colour', 'high_material'})
        or (isinstance(n, ast.ClassDef) and n.name == 'Const')
        or (isinstance(n, ast.Assign) and any(getattr(t, 'id', None) == 'GROUP_COLOUR' for t in n.targets))]
with tempfile.TemporaryDirectory() as tmp:
    ns = {'bpy': bpy, 'np': np, 're': re, 'os': os, 'math': math, 'json': json, 'Path': Path,
          'TEX': Path(tmp), 'TEX_MAX': 1024, 'saved_tex': {}, 'color_eval': color_eval}
    exec(compile(ast.Module(body=keep, type_ignores=[]), 'furn_web', 'exec'), ns)
    info = ns['high_material'](material()[0])
    assert info['rome'] and info['rough'] == .5 and info['metal'] == 0, info
    info = ns['high_material'](material('EXTEND', rough_default=0.0)[0])
    assert info['rome'] is None and info['rough'] == .5 and info['metal'] == 0.0, info
print('METALLIC_ROUGHNESS_OK packed', W, 'x', H, 'max error', float(err))
