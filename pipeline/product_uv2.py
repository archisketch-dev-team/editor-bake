"""Add the lightmap UV channel (TEXCOORD_1) to a catalog furniture GLB that lacks it.

Run with Blender: blender -b --factory-startup --python product_uv2.py -- in.glb out.glb
Meshes that already have two UV layers are left untouched. UV0 is never edited.
The unwrap is the same one the furniture bake uses (auto_chart.unwrap).
"""
import os
import sys

import bpy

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
        mesh.uv_layers.new(name=UV2)
        info = auto_chart.unwrap(obj, UV2, TEX_PX, margin_px=2)
        made += 1
        print('PRODUCT_UV2', name, info, flush=True)
    bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_texcoords=True,
                              export_apply=False, export_yup=True)
    print(f'PRODUCT_UV2 done: created {made}, kept {skipped}', flush=True)


main()
