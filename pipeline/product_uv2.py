"""Add the lightmap UV channel (TEXCOORD_1) to a catalog furniture GLB that lacks it.

Run with Blender: blender -b --factory-startup --python product_uv2.py -- in.glb out.glb
Meshes that already have two UV layers are left untouched. UV0 is never edited.
Same rule as the furniture bake (furn_lm.lightmap_uv): a clean UV0 (inside 0-1, no overlapping faces) is
copied and its islands re-packed with UVPackmaster to fill the square (auto_chart.repack); any other UV0 gets
a new unwrap (auto_chart.unwrap). Both packs use the same pixel margin.
"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import auto_chart  # noqa: E402

UV2 = 'ArchiFurnitureUV'
TEX_PX = int(os.environ.get('EB_PRODUCT_UV2_TEX_PX', '1024'))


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
        if len(mesh.uv_layers) >= 2:
            skipped += 1
            continue
        if not mesh.uv_layers:
            mesh.uv_layers.new(name='UVMap')   # keep UV0 as TEXCOORD_0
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
