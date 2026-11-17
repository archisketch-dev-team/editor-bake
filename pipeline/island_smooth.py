"""Smooth the noise OIDN leaves on small / narrow UV islands of a denoised lightmap, inside each island only.

Measured on the 4096 space sheet (64 spp): OIDN cleans big wall and ceiling islands (relative texel noise
0.17 -> 0.003) but leaves narrow wall strips (soffit above the door 0.23 -> 0.16, wall strip 0.17 -> 0.14),
also when the island is denoised alone. Those strips are the speckled bands seen on the web walls.

Per UV island (texels of one island never mix with another, so seams and island borders stay as they are):
  smooth = normalized box^3 (~Gaussian, ISM_SIGMA texels) of the island's own texels
  weight = clip((local noise - ISM_T0) / (ISM_T1 - ISM_T0), 0, 1)     local noise = |y - box3(y)| / box3(y), 5x5 mean
  out    = dn * (1 - weight) + smooth * weight
so islands OIDN already cleaned (weight 0) are not touched, and shading edges keep their OIDN result where the
texel noise is low. Margin texels next to an island are refreshed from the island's smoothed edge.

Run: blender -b <prebake_combined.blend> --python island_smooth.py -- <object> <uv_layer> <dn_exr> [<dn_exr> ...]
     (in place; tile number from the file name, <name>.<tile>.exr)
Env: ISM_SIGMA (2.0), ISM_T0 (0.02), ISM_T1 (0.06), ISM_MARGIN (4)"""
import bpy, bmesh, sys, os, json, time
import numpy as np

args = sys.argv[sys.argv.index('--') + 1:]
obj_name, uv_name, paths = args[0], args[1], args[2:]
SIGMA = float(os.environ.get('ISM_SIGMA', '2.0'))
T0, T1 = float(os.environ.get('ISM_T0', '0.02')), float(os.environ.get('ISM_T1', '0.06'))
MARGIN = int(os.environ.get('ISM_MARGIN', '4'))
t_start = time.perf_counter()
obj = bpy.data.objects[obj_name]
bm = bmesh.new(); bm.from_mesh(obj.data); bm.faces.ensure_lookup_table()
uvl = bm.loops.layers.uv[uv_name]

# UV islands: faces joined across an edge when both edge ends have the same UV on both sides
parent = list(range(len(bm.faces)))


def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]; i = parent[i]
    return i


for e in bm.edges:
    lf = e.link_loops
    if len(lf) != 2:
        continue
    a, b = lf
    # loop a goes v0->v1 on face A; on face B the same edge runs the other way
    ua0, ua1 = a[uvl].uv, a.link_loop_next[uvl].uv
    ub0, ub1 = b.link_loop_next[uvl].uv, b[uvl].uv
    if (ua0 - ub0).length < 1e-6 and (ua1 - ub1).length < 1e-6:
        ra, rb = find(a.face.index), find(b.face.index)
        if ra != rb:
            parent[ra] = rb
isl = np.array([find(i) for i in range(len(bm.faces))])
_, isl = np.unique(isl, return_inverse=True)
tris = []                                  # (tile, island, uv0, uv1, uv2)
for f in bm.faces:
    lp = f.loops
    for t in range(1, len(lp) - 1):
        u = [lp[0][uvl].uv.copy(), lp[t][uvl].uv.copy(), lp[t + 1][uvl].uv.copy()]
        tile = 1001 + int(np.floor(min(x.x for x in u) + 1e-7)) + 10 * int(np.floor(min(x.y for x in u) + 1e-7))
        tris.append((tile, isl[f.index], u))


def raster(tile, w, h):
    """island id per texel (-1 = no face), texel centres inside the UV triangle"""
    ids = np.full((h, w), -1, np.int32)
    ox, oy = (tile - 1001) % 10, (tile - 1001) // 10
    for tt, i, u in tris:
        if tt != tile:
            continue
        p = np.array([[(x.x - ox) * w, (x.y - oy) * h] for x in u])
        x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, w), min(y1, h)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]; px = xx + .5; py = yy + .5
        (ax, ay), (bx, by), (cx, cy) = p
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-12:
            continue
        l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / d
        l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / d
        ins = (l1 >= -1e-6) & (l2 >= -1e-6) & (1 - l1 - l2 >= -1e-6)
        ids[y0:y1, x0:x1][ins] = i
    return ids


def box(x, r):
    if r <= 0:
        return x
    k = 2 * r + 1
    pad = [(r + 1, r), (r + 1, r)] + [(0, 0)] * (x.ndim - 2)
    c = np.cumsum(np.cumsum(np.pad(x, pad), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def gauss(x, sigma):
    r = max(int(round(sigma * 0.9)), 1)        # box^3 with this radius has std ~ sigma
    return box(box(box(x, r), r), r)


stats = {}
for p in paths:
    tile = int(p.rsplit('.', 2)[-2])
    im = bpy.data.images.load(p)
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, 4)
    rgb = a[..., :3].copy()
    ids = raster(tile, w, h)
    out = rgb.copy()
    touched = 0
    nisl = 0
    for i in np.unique(ids[ids >= 0]):
        ys, xs = np.nonzero(ids == i)
        R = int(3 * SIGMA) + 4
        y0, y1 = max(ys.min() - R, 0), min(ys.max() + R + 1, h)
        x0, x1 = max(xs.min() - R, 0), min(xs.max() + R + 1, w)
        m = (ids[y0:y1, x0:x1] == i).astype(np.float32)
        c = rgb[y0:y1, x0:x1]
        lum = c.mean(2)
        b3 = box(lum * m, 1) / np.maximum(box(m, 1), 1e-6)
        nz = np.abs(lum - b3) / np.maximum(b3, 1e-4) * m
        loc = box(nz, 2) / np.maximum(box(m, 2), 1e-6)
        wgt = np.clip((loc - T0) / (T1 - T0), 0, 1) * m
        if not (wgt > 0).any():
            continue
        nisl += 1
        sm = gauss(c * m[..., None], SIGMA) / np.maximum(gauss(m, SIGMA), 1e-6)[..., None]
        o = c * (1 - wgt[..., None]) + sm * wgt[..., None]
        sel = m > 0
        out[y0:y1, x0:x1][sel] = o[sel]
        touched += int((wgt > 0).sum())
        # margin texels next to the island: from the nearest smoothed island texel (MARGIN rounds of growth)
        if MARGIN:
            v = np.where(sel[..., None], o, 0); k = sel.copy()
            free = ids[y0:y1, x0:x1] < 0
            for _ in range(MARGIN):
                acc = np.zeros_like(v); cnt = np.zeros(k.shape + (1,), np.float32)
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    kk = np.roll(k, (dy, dx), (0, 1))[..., None]; acc += np.roll(v, (dy, dx), (0, 1)) * kk; cnt += kk
                g = (~k) & free & (cnt[..., 0] > 0)
                v[g] = acc[g] / cnt[g]; k |= g
            g = k & ~sel
            out[y0:y1, x0:x1][g] = v[g]
    a[..., :3] = out
    im.pixels.foreach_set(a.ravel()); im.update()
    im.filepath_raw = p + '.ism.exr'; im.file_format = 'OPEN_EXR'
    sc = bpy.context.scene; f = sc.render.image_settings
    f.file_format = 'OPEN_EXR'; f.color_depth = '32'; f.color_mode = 'RGB'; f.exr_codec = 'ZIP'
    im.save_render(p + '.ism.exr', scene=sc)
    bpy.data.images.remove(im)
    os.replace(p + '.ism.exr', p)
    stats[tile] = {'islands': int(ids.max() + 1), 'islands_smoothed': nisl, 'texels_smoothed': touched,
                   'face_texels': int((ids >= 0).sum())}
print('ISLAND_SMOOTH', obj_name, json.dumps({'sigma': SIGMA, 't0': T0, 't1': T1, 'tiles': stats,
                                              'sec': round(time.perf_counter() - t_start, 1)}), flush=True)
