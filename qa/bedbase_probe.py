"""bed_base QA camera: which materials fill the view, their texel density (atlas texels per
cm2) and how much of each face's texel the bake actually wrote (raw), old vs cache setup."""
import collections, json, os, sys
import bpy
import numpy as np
from mathutils import Vector

out = {}
for tag, blend, raw in zip(('old', 'new'), sys.argv[sys.argv.index('--') + 1::2], sys.argv[sys.argv.index('--') + 2::2]):
    bpy.ops.wm.open_mainfile(filepath=blend)
    sc = bpy.data.scenes['Scene']
    fh = sc.objects['Furniture_High']; me = fh.data
    names = [s.material.name if s.material else None for s in fh.material_slots]
    b = lambda p: Vector((p[0], -p[2], p[1])) * 10
    pos, tgt = b([9.8, 0.4, -6.8]), b([8.4, 0.15, -5.4])
    fwd = (tgt - pos).normalized(); right = fwd.cross(Vector((0, 0, 1))).normalized(); up = right.cross(fwd)
    dg = bpy.context.evaluated_depsgraph_get()
    hits = collections.Counter(); faces = {}
    for iy in range(-8, 9):
        for ix in range(-14, 15):
            d = (fwd + right * ix * 0.05 + up * iy * 0.05).normalized()
            h = sc.ray_cast(dg, pos, d, distance=200)
            if h[0] and h[4].name == 'Furniture_High':
                f = h[3]; m = names[me.polygons[f].material_index]
                hits[m] += 1; faces.setdefault(m, []).append(f)
    uvl = me.uv_layers['SimpleBake'].data
    res = {}
    cache = {}
    for m, n in hits.most_common(4):
        tex, written = [], []
        for f in faces[m]:
            p = me.polygons[f]
            uv = np.array([uvl[li].uv[:] for li in p.loop_indices])
            a_uv = 0.5 * abs(np.cross(uv[1] - uv[0], uv[2] - uv[0])) if len(uv) == 3 else 0
            tex.append(a_uv * 4096 * 4096 / max(p.area * 100, 1e-9))
            c = uv.mean(0); t = 1001 + int(c[0] // 1) + 10 * int(c[1] // 1)
            pth = os.path.join(raw, f'Furniture_High_combined.{t}.exr')
            if pth not in cache:
                im = bpy.data.images.load(pth); w, hh = im.size
                a = np.empty(w * hh * 4, np.float32); im.pixels.foreach_get(a); cache[pth] = a.reshape(hh, w, 4)[..., :3].mean(2)
                bpy.data.images.remove(im)
            A = cache[pth]; hh, w = A.shape
            written.append(float(A[int((c[1] % 1) * hh), int((c[0] % 1) * w)]) > 0)
        res[m] = {'hits': n, 'texels_per_cm2_med': round(float(np.median(tex)), 3), 'written_share': round(float(np.mean(written)), 2)}
    out[tag] = res
print('BEDBASE', json.dumps(out), flush=True)
