"""Windows Blender: compositor Denoise on GPU for baked EXR tiles (in place).
Run: blender.exe -b --python gpu_dn_win.py -- <device CPU|GPU> <exr> [<exr> ...]
     or  -- <device> @<listfile>   (one path per line)
"""
import json, os, sys, time
import bpy

args = sys.argv[sys.argv.index('--') + 1:]
dev, paths = args[0], args[1:]
if paths and paths[0].startswith('@'):
    paths = [l.strip() for l in open(paths[0][1:], encoding='utf-8') if l.strip()]
s = bpy.context.scene
s.use_nodes = True if hasattr(s, 'use_nodes') else None
tree = s.compositing_node_group if hasattr(s, 'compositing_node_group') else s.node_tree
if tree is None:
    tree = bpy.data.node_groups.new('dn', 'CompositorNodeTree')
    s.compositing_node_group = tree
for n in list(tree.nodes):
    tree.nodes.remove(n)
img_n = tree.nodes.new('CompositorNodeImage')
dn = tree.nodes.new('CompositorNodeDenoise')
try:
    out = tree.nodes.new('NodeGroupOutput')
    tree.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    tree.links.new(dn.outputs[0], out.inputs[0])
except Exception:
    out = tree.nodes.new('CompositorNodeComposite')
    tree.links.new(dn.outputs[0], out.inputs[0])
tree.links.new(img_n.outputs[0], dn.inputs[0])
s.render.compositor_device = dev
s.render.image_settings.file_format = 'OPEN_EXR'
s.render.image_settings.color_depth = '32'
s.render.image_settings.color_mode = 'RGB'
s.render.image_settings.exr_codec = 'ZIP'
s.view_settings.view_transform = 'Standard'
s.render.resolution_percentage = 100
t0 = time.perf_counter()
# UV-gap pre-fill: OIDN runs on the whole tile, and the empty texels between islands (0)
# pulled island borders dark (space, c32: dark margin texels 97k raw -> 255k denoised).
# Texels that are neither on a face (coverage cache) nor written by the bake are filled
# from their neighbours first, so the denoiser only ever sees lit-looking context.
import numpy as np
COVER = None
if os.environ.get('DN_COVER') and os.path.exists(os.environ['DN_COVER']):
    COVER = np.load(os.environ['DN_COVER'])


def prefill(im, p):
    t = p.rsplit('.', 2)[-2]
    if t not in COVER.files:
        return
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, 4)
    known = np.unpackbits(COVER[t])[:w * h].astype(bool).reshape(h, w) | (a[..., :3].max(2) > 0)
    if known.all() or not known.any():
        return
    v, m = a[..., :3].copy(), known.copy()
    for _ in range(64):
        if m.all():
            break
        acc = np.zeros_like(v); cnt = np.zeros((h, w, 1), np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sm = np.roll(m, (dy, dx), (0, 1))[..., None]
            acc += np.roll(v, (dy, dx), (0, 1)) * sm; cnt += sm
        grow = (~m) & (cnt[..., 0] > 0)
        v[grow] = acc[grow] / cnt[grow]; m |= grow
    v[~m] = v[known].mean(0)
    a[..., :3] = v
    im.pixels.foreach_set(a.ravel())
    im.update()
NORMAL_DIR = os.environ.get('DN_NORMAL_DIR')     # edge-aware: OIDN normal guide (-1..1 EXR, same tile number)
nrm_n = None
if NORMAL_DIR:
    nrm_n = tree.nodes.new('CompositorNodeImage')
    tree.links.new(nrm_n.outputs[0], dn.inputs['Normal'])
    alb = tree.nodes.new('CompositorNodeRGB')          # OIDN uses the normal only with an albedo
    alb.outputs[0].default_value = (1, 1, 1, 1)
    tree.links.new(alb.outputs[0], dn.inputs['Albedo'])
print('GPUDN_GUIDE', json.dumps({'normal_dir': NORMAL_DIR, 'cover': COVER is not None,
                                 'inputs': [i.name for i in dn.inputs if i.is_linked]}), flush=True)
for p in paths:
    im = bpy.data.images.load(p)
    if COVER is not None:
        prefill(im, p)
    if nrm_n is not None:
        tile = p.rsplit('.', 2)[-2]
        nrm_n.image = bpy.data.images.load(os.path.join(NORMAL_DIR, f'space_normal.{tile}.exr'), check_existing=True)
    s.render.resolution_x, s.render.resolution_y = im.size
    img_n.image = im
    bpy.ops.render.render(use_viewport=False, scene=s.name)
    bpy.data.images['Render Result'].save_render(p + '.dn.exr', scene=s)
    bpy.data.images.remove(im)
    os.replace(p + '.dn.exr', p)
print('GPUDN', dev, len(paths), 'tiles', round(time.perf_counter() - t0, 2), 's', flush=True)
