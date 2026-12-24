"""Add the lightmap UV channel (TEXCOORD_1) to a catalog furniture GLB that lacks it.

Run with Blender: blender -b --factory-startup --python product_uv2.py -- in.glb out.glb
Meshes that already have two UV layers are left untouched. UV0 is never edited.
Same rule as the furniture bake (furn_lm.lightmap_uv): a clean UV0 (inside 0-1, no overlapping faces) is
copied and its islands re-packed with UVPackmaster to fill the square (auto_chart.repack); any other UV0 gets
a new unwrap (auto_chart.unwrap). Both packs use the same pixel margin.

EB_UV2_RECHART=1 (product_lod_s3.py sets it when glb_uv2.mjs check finds a fragmented UV2): every mesh, also one
that already has a UV2, gets a new unwrap on its welded topology. A model whose faces are all split apart (common
for SketchUp exports) otherwise unwraps into one island per face, and a LOD cannot cross those island borders
(2026-12-11, multi-desk set: 165,729 islands, median 1 triangle, LODs stuck at 90%; after welding 29,301 islands).
Welding only joins the topology for the charts: the per-corner normals are kept and set back, UV0 is per corner too.
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto_chart  # noqa: E402

UV2 = 'ArchiFurnitureUV'
TEX_PX = int(os.environ.get('EB_PRODUCT_UV2_TEX_PX', '1024'))
RECHART = os.environ.get('EB_UV2_RECHART') == '1'


def weld_keep_normals(obj):
    """Merge vertices at the same position (topology only), keeping every corner normal as it was."""
    import bmesh
    me = obj.data
    normals = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get('vector', normals)
    keep = me.attributes.new('eb_nrm', 'FLOAT_VECTOR', 'CORNER')
    keep.data.foreach_set('vector', normals)
    bm = bmesh.new()
    bm.from_mesh(me)
    before = len(bm.verts)
    size = max(obj.dimensions) or 1.0
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=size * 1e-7)
    after = len(bm.verts)
    bm.to_mesh(me)
    bm.free()
    back = np.empty(len(me.loops) * 3, np.float32)
    me.attributes['eb_nrm'].data.foreach_get('vector', back)
    me.normals_split_custom_set(back.reshape(-1, 3))
    me.attributes.remove(me.attributes['eb_nrm'])
    return before, after


def main():
    src, dst = sys.argv[sys.argv.index('--') + 1:][:2]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)

    owners = {}
    for obj in bpy.data.objects:
        if obj.type == 'MESH' and obj.data.polygons and obj.data.name not in owners:
            owners[obj.data.name] = obj
    made = skipped = 0
    for name, obj in owners.items():
        mesh = obj.data
        if len(mesh.uv_layers) >= 2 and not RECHART:
            skipped += 1
            continue
        if not mesh.uv_layers:
            # Keep UV0 as TEXCOORD_0. RECHART: all zero, not one triangle per face, which would split every vertex
            # and stop the LOD tool early (a 15,364 triangle model: LOD0 24,789 -> 9,625 vertices).
            mesh.uv_layers.new(name='UVMap', do_init=not RECHART)
        if RECHART:
            v0, v1 = weld_keep_normals(obj)
            if len(mesh.uv_layers) < 2:
                mesh.uv_layers.new(name=UV2)
            uv2 = mesh.uv_layers[1].name
            mesh.uv_layers.active = mesh.uv_layers[uv2]
            info = {'from': 'rechart', 'welded': [v0, v1], **auto_chart.unwrap(obj, uv2, TEX_PX, margin_px=2)}
            mesh.uv_layers[0].active_render = True
            info['fill'] = round(auto_chart.uv_fill(mesh, uv2), 3)
            made += 1
            print('PRODUCT_UV2', name, info, flush=True)
            continue
        uv0 = mesh.uv_layers[0].name
        clean, oob, overlap = auto_chart.render_uv_check(obj, uv0)
        mesh.uv_layers.new(name=UV2)
        info = None
        if clean:
            buf = np.empty(len(mesh.loops) * 2, np.float32)
            mesh.uv_layers[uv0].data.foreach_get('uv', buf)
            mesh.uv_layers[UV2].data.foreach_set('uv', buf)
            info = {'from': 'uv0', **auto_chart.repack(obj, UV2, TEX_PX, margin_px=2)}
            if not auto_chart.inside_unit_object(obj, UV2):
                info = None   # pack failed: unwrap instead
        if info is None:
            mesh.uv_layers.active = mesh.uv_layers[UV2]
            info = {'from': 'unwrap', 'uv0_oob': oob, 'uv0_overlap': overlap,
                    **auto_chart.unwrap(obj, UV2, TEX_PX, margin_px=2)}
        mesh.uv_layers[uv0].active_render = True
        info['fill'] = round(auto_chart.uv_fill(mesh, UV2), 3)
        made += 1
        print('PRODUCT_UV2', name, info, flush=True)
    bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_texcoords=True,
                              export_apply=False, export_yup=True)
    print(f'PRODUCT_UV2 done: created {made}, kept {skipped}', flush=True)


main()
