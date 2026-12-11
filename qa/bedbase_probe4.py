"""Crop the atlas region of the camera-visible faces of material X and save it as PNG
(old and cache bake side by side), to see whether the per-point difference is a pattern."""
import os, sys
import bpy
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index('--') + 1:]
mat, outdir = args[0], args[1]
pairs = list(zip(args[2::3], args[3::3], args[4::3]))  # (tag, blend, bakedir)
b = lambda p: Vector((p[0], -p[2], p[1])) * 10
pos, tgt = b([9.8, 0.4, -6.8]), b([8.4, 0.15, -5.4])
fwd = (tgt - pos).normalized(); right = fwd.cross(Vector((0, 0, 1))).normalized(); up = right.cross(fwd)
for tag, blend, raw in pairs:
    bpy.ops.wm.open_mainfile(filepath=blend)
    sc = bpy.data.scenes['Scene']; fh = sc.objects['Furniture_High']; me = fh.data
    names = [s.material.name if s.material else None for s in fh.material_slots]
    dg = bpy.context.evaluated_depsgraph_get()
    faces = set()
    for iy in range(-16, 17):
        for ix in range(-28, 29):
            d = (fwd + right * ix * 0.025 + up * iy * 0.025).normalized()
            h = sc.ray_cast(dg, pos, d, distance=200)
            if h[0] and h[4].name == 'Furniture_High' and names[me.polygons[h[3]].material_index] == mat:
                faces.add(h[3])
    uvl = me.uv_layers['SimpleBake'].data
    for f in sorted(faces):
        p = me.polygons[f]
        uv = np.array([uvl[li].uv[:] for li in p.loop_indices])
        t = 1001 + int(uv[:, 0].mean() // 1) + 10 * int(uv[:, 1].mean() // 1)
        im = bpy.data.images.load(os.path.join(raw, f'Furniture_High_combined.{t}.exr')); w, hh = im.size
        a = np.empty(w * hh * 4, np.float32); im.pixels.foreach_get(a); A = a.reshape(hh, w, 4)
        bpy.data.images.remove(im)
        q = (uv % 1) * [w, hh]
        x0, y0 = np.floor(q.min(0)).astype(int) - 4; x1, y1 = np.ceil(q.max(0)).astype(int) + 4
        C = A[max(y0, 0):y1, max(x0, 0):x1].copy()
        C[..., :3] = np.clip(C[..., :3] / 0.4, 0, 1) ** (1 / 2.2); C[..., 3] = 1
        ch, cw = C.shape[:2]
        o = bpy.data.images.new('crop', cw, ch, float_buffer=False)
        o.pixels.foreach_set(C.ravel()); o.filepath_raw = os.path.join(outdir, f'bb_{tag}_f{f}.png'); o.file_format = 'PNG'; o.save()
        n = me.polygons[f].normal
        print('BB4', tag, f, 'verts', len(p.vertices), 'area_cm2', round(p.area * 100, 1), 'crop', cw, ch, 'normal', tuple(round(c, 2) for c in n), flush=True)
