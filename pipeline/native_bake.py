"""Blender's own bake (bpy.ops.object.bake) instead of SimpleBake, same output files.

SimpleBake, per pass: duplicates every material of the target (280 on the furniture)
twice for backup / working copies, restores them after, plus checks; that wrapper cost
is what this replaces. Here: one tiled float image (UDIM tiles as the UV uses them), one
image node made active in each material, bake with the scene's bake settings
(scene.render.bake: pass filter, margin, margin type), save as <prefix>_<name>.<UDIM>.exr.
The image carries the SB_* keys the existing denoise_images() reads.
"""
import bpy
import numpy as np


def uv_tiles(obj, uv_name):
    uv = np.empty(len(obj.data.loops) * 2, np.float32)
    obj.data.uv_layers[uv_name].data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    return sorted({1001 + int(u) + 10 * int(v) for u, v in np.floor(uv).astype(int)})


def tiled_image(name, size, tiles):
    img = bpy.data.images.new(name, size, size, float_buffer=True, alpha=False, tiled=True)
    img.generated_color = (0, 0, 0, 1)
    area = bpy.context.screen.areas[0]
    old = area.type
    area.type = 'IMAGE_EDITOR'
    area.spaces[0].image = img
    with bpy.context.temp_override(area=area):
        if tiles and tiles[0] != 1001:
            img.tiles[0].number = tiles[0]
        for t in tiles[1:]:
            bpy.ops.image.tile_add(number=t, count=1, label='', fill=True, color=(0, 0, 0, 1),
                                   generated_type='BLANK', width=size, height=size, float=True, alpha=False)
    area.type = old
    return img


def bake(obj, kind, img_name, out_dir, size, uv_name):
    """Bake one pass of obj into a new tiled image; returns [image] (saved)."""
    tiles = uv_tiles(obj, uv_name)
    img = tiled_image(img_name, size, tiles)
    me = obj.data
    me.uv_layers.active = me.uv_layers[uv_name]
    made = []
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        n = mat.node_tree.nodes.new('ShaderNodeTexImage')
        n.image = img
        mat.node_tree.nodes.active = n
        made.append((mat.node_tree, n))
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    scene = bpy.context.scene
    scene.render.bake.target = 'IMAGE_TEXTURES'
    scene.render.bake.use_selected_to_active = False
    try:
        res = bpy.ops.object.bake(type=kind, use_clear=True)
    finally:
        for tree, n in made:
            tree.nodes.remove(n)
    path = f'{out_dir}/{img_name}.<UDIM>.exr'
    img.filepath_raw = path
    img.file_format = 'OPEN_EXR'
    scene.render.image_settings.file_format = 'OPEN_EXR'
    img.save()
    img.filepath = path
    img['SB_bit_depth'] = '32'
    img['SB_channels'] = 'RGB'
    img['SB_exr_codec'] = 'ZIP'
    return [img], list(res)
