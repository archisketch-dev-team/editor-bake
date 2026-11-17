"""Denoised bake EXR tiles -> 8-bit PNG with the AgX view (look 'AgX - High Contrast') applied.
Run: blender -b --factory-startup --python exr_to_agx_png.py -- <out_dir> <exr> [<exr> ...]
"""
import os, sys
import bpy

args = sys.argv[sys.argv.index('--') + 1:]
out_dir, paths = args[0], args[1:]
os.makedirs(out_dir, exist_ok=True)
s = bpy.context.scene
s.display_settings.display_device = 'sRGB'
s.view_settings.view_transform = 'AgX'
try:
    s.view_settings.look = 'AgX - High Contrast'
except TypeError:
    s.view_settings.look = 'High Contrast'
s.view_settings.exposure = 0.0
s.view_settings.gamma = 1.0
f = s.render.image_settings
f.file_format = 'PNG'
f.color_mode = 'RGB'
f.color_depth = '8'
f.compression = 90
for p in paths:
    im = bpy.data.images.load(p)
    dst = os.path.join(out_dir, os.path.basename(p)[:-4] + '.png')
    im.save_render(dst, scene=s)   # applies the scene view transform + look
    bpy.data.images.remove(im)
print('AGXPNG', len(paths), out_dir, s.view_settings.view_transform, s.view_settings.look, flush=True)
