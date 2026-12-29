"""Denoised bake EXR tiles -> 8-bit PNG with the AgX view (look 'AgX - High Contrast') applied.
Run: blender -b --factory-startup --python exr_to_agx_png.py -- <out_dir> <exr> [<exr> ...]
 or without Blender, with the Python that ships in the Blender folder (numpy + OpenEXR + PyOpenColorIO + OpenImageIO;
 run_pipeline.sh default for GLIM, EB_POST_BLENDER=1 = the Blender run above):
     <blender dir>/5.3/python/bin/python3.13 exr_to_agx_png.py <out_dir> <exr> [<exr> ...]
The plain-Python path applies the same OCIO transform Blender's save_render does (look 'AgX - High Contrast', view AgX,
display sRGB, exposure 0, gamma 1) from Blender's own config.ocio, then rounds to 8 bit.
"""
import os, sys
try:
    import bpy
except ImportError:
    bpy = None

if not bpy:
    import numpy as np
    import OpenEXR, OpenImageIO as oiio, PyOpenColorIO as OCIO

    def convert(path, out_dir, proc_dec, proc_view):
        f = OpenEXR.File(path)
        ch = f.channels()
        px = ch['RGB'] if 'RGB' in ch else ch['RGBA']
        x = np.ascontiguousarray(px.pixels[..., :3], dtype=np.float32)
        # Blender decodes an EXR whose header says colorInteropID srgb_rec709_display (what Blender wrote) back to
        # linear on load; the post step writes its sheets that way
        if f.header().get('colorInteropID') == 'srgb_rec709_display':
            proc_dec.applyRGB(x)
        proc_view.applyRGB(x)
        out = np.ascontiguousarray(np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8))
        dst = os.path.join(out_dir, os.path.basename(path)[:-4] + '.png')
        spec = oiio.ImageSpec(out.shape[1], out.shape[0], 3, oiio.UINT8)
        spec.attribute('png:compressionLevel', 6)      # level 9 is 5x slower for 1.5 % smaller files
        o = oiio.ImageOutput.create(dst)
        if not (o and o.open(dst, spec) and o.write_image(out) and o.close()):
            raise RuntimeError(f'Could not write {dst}: {o.geterror() if o else oiio.geterror()}')

    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    out_dir, paths = a[0], a[1:]
    os.makedirs(out_dir, exist_ok=True)
    cfg = OCIO.Config.CreateFromFile(os.environ.get('OCIO') or os.path.join(sys.prefix, '..', 'datafiles', 'colormanagement', 'config.ocio'))
    grp = OCIO.GroupTransform()
    grp.appendTransform(OCIO.LookTransform('Linear Rec.709', 'Linear Rec.709', 'AgX - High Contrast'))
    dvt = OCIO.DisplayViewTransform(); dvt.setSrc('Linear Rec.709'); dvt.setDisplay('sRGB'); dvt.setView('AgX')
    grp.appendTransform(dvt)
    dec = cfg.getProcessor('sRGB', 'Linear Rec.709').getDefaultCPUProcessor()
    view = cfg.getProcessor(grp).getDefaultCPUProcessor()
    for p in paths:
        convert(p, out_dir, dec, view)
    print('AGXPNG', len(paths), out_dir, 'AgX', 'AgX - High Contrast', flush=True)
    sys.exit(0)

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
