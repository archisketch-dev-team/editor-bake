"""Fixed cameras (viewer positions, metres, y up) -> Cycles renders of a result blend
(materials = bake map only, emission). Run: blender -b --python qa_render.py -- <result.blend> <out_prefix>"""
import os, sys
import bpy
from mathutils import Vector

src, pre = sys.argv[sys.argv.index('--') + 1:]
V = {'sofa': ([2.6, 2.4, -4.6], [1.0, 0.8, -4.6]),
     'sofa_base': ([2.6, 0.45, -6.2], [1.2, 0.15, -4.6]),
     'kitchen': ([-4.26, 2.2, -5.2], [-4.26, 0.9, -4.0]),
     'bed': ([9.6, 2.0, -6.4], [7.4, 0.9, -5.2]),
     'bed_base': ([9.8, 0.4, -6.8], [8.4, 0.15, -5.4]),
     'wardrobe': ([9.0, 1.6, -6.4], [11.9, 1.3, -5.0]),
     'lamp_curtain': ([4.6, 1.5, -3.6], [6.2, 1.5, -1.2])}
bpy.ops.wm.open_mainfile(filepath=src)
sc = bpy.data.scenes['Scene']
cam = bpy.data.objects.new('QA_CAM', bpy.data.cameras.new('QA_CAM')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens = 24; cam.data.clip_start = 0.05
sc.render.engine = 'CYCLES'
pr = bpy.context.preferences.addons['cycles'].preferences
kind = os.environ.get('QA_DEVICE', 'CUDA')      # the reference renders were made on CUDA
pr.compute_device_type = kind; pr.get_devices()
for d in pr.devices:
    d.use = d.type == kind
sc.cycles.device = 'GPU'; sc.cycles.samples = 16; sc.cycles.use_denoising = False
sc.render.use_compositing = False
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 800, 450, 100
sc.render.image_settings.file_format = 'PNG'
b = lambda p: Vector((p[0], -p[2], p[1])) * 10
for k, (p, t) in V.items():
    cam.location = b(p)
    cam.rotation_euler = (b(t) - b(p)).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'{pre}_{k}.png'
    bpy.ops.render.render(write_still=True)
print('QA_DONE', pre, flush=True)
