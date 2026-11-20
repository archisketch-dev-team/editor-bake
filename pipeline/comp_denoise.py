"""Denoise baked lightmap EXR tiles in place with the compositor graph of assets/comp_denoise.blend
(made by hand on 2026-11-18 from the user's test.blend; it removed the wall blotches that OIDN alone left):
    Image -> Denoise (Prefilter Fast) = D
    mask  = Dilate/Erode Feather -20 px ( Exposure +2 ( D > 0.03 ) )      lit texels, 20 px in from dark ones
    out   = Mix(D, Gaussian Blur 20 px (D), mask)                          blur only well inside lit areas
The node settings are read from the blend, nothing is re-typed here. The user's test ran on an sRGB JPEG of a
post EXR (values clipped to 1, Denoise HDR off); the bake EXR is HDR, so COMP_HDR=1 (default) switches the
Denoise node to HDR and keeps values above 1 (window and sun texels) instead of clipping them.
Input: the post EXR (LM_ZERO=keep in the user's test: dark / buried zeros stay 0 and keep the blur out).
Run: blender -b --factory-startup --python comp_denoise.py -- <comp_denoise.blend> <exr> [<exr> ...]
Env: COMP_HDR (1), COMP_DEVICE (CPU), COMP_DENOISE_DEVICE (AUTO, CPU or GPU).
GPU denoising can run with the CPU compositor. Blender falls back to CPU if needed."""
import bpy, sys, os, time, json

args = sys.argv[sys.argv.index('--') + 1:]
tpl, paths = args[0], args[1:]
t0 = time.perf_counter()
info = []
compositor_device = os.environ.get('COMP_DEVICE', 'CPU')
denoise_device = os.environ.get('COMP_DENOISE_DEVICE', 'AUTO')
for p in paths:
    tf = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=tpl)
    s = bpy.context.scene
    nt = getattr(s, 'compositing_node_group', None) or s.node_tree
    den = next(n for n in nt.nodes if n.bl_idname == 'CompositorNodeDenoise')
    src = den.inputs['Image'].links[0].from_node
    for n in [n for n in nt.nodes if n.bl_idname in ('CompositorNodeRLayers', 'CompositorNodeViewer')
              or (n.bl_idname == 'CompositorNodeImage' and n != src)]:
        nt.nodes.remove(n)                      # unused inputs of the test file: nothing else gets rendered
    im = bpy.data.images.load(p)      # default colourspace from the file, as every other pipeline step reads it
    src.image = im
    if os.environ.get('COMP_HDR', '1') == '1':
        den.inputs['HDR'].default_value = True
    if 'Furniture' in os.path.basename(p) and os.environ.get('COMP_BLUR_FURNITURE', '0') != '1':
        # furniture atlas: many small islands of different parts 8 px apart; the 20 px blur is not
        # island-aware and pulled bright neighbours (light strips, worktop edges) into cabinet doors
        # (bright smears on the web, 2026-11-18). Furniture keeps the Denoise output only.
        go = next(n for n in nt.nodes if n.bl_idname == 'NodeGroupOutput')
        nt.links.new(den.outputs['Image'], go.inputs[0])
    w, h = im.size
    r = s.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    try:
        r.engine = 'BLENDER_WORKBENCH'
    except TypeError:
        pass
    r.use_compositing = True
    r.compositor_device = compositor_device
    r.compositor_denoise_device = denoise_device
    s.view_settings.view_transform = 'Standard'
    f = r.image_settings
    f.file_format = 'OPEN_EXR'; f.color_depth = '32'; f.color_mode = 'RGB'; f.exr_codec = 'ZIP'
    out = p + '.comp.exr'
    r.filepath = out
    bpy.ops.render.render(write_still=True)
    if not os.path.exists(out):
        raise SystemExit(f'compositor wrote no file for {p}')
    os.replace(out, p)
    info.append([os.path.basename(p), round(time.perf_counter() - tf, 1)])
print('COMP_DENOISE', json.dumps({'tiles': info, 'sec': round(time.perf_counter() - t0, 1),
      'compositor_device': compositor_device, 'requested_denoise_device': denoise_device}), flush=True)
