"""Post-process blur of a denoised lightmap inside each UV island (texels of one island never mix
with another, so seams and island borders stay as they are). A light / shadow lightmap carries no
surface texture, so its remaining sample noise can be smoothed instead of baked away with more samples.

Measured on the 4096 space sheet (64 spp): OIDN cleans big wall and ceiling islands (relative texel noise
0.17 -> 0.003) but leaves narrow wall strips (soffit above the door 0.23 -> 0.16), also when the island is
denoised alone. Those strips are the speckled bands seen on the web walls.

Filter, per texel i over the neighbours j of the same island within ISM_RADIUS:
  w_ij = gauss(|i - j|, ISM_SIGMA) x exp(-0.5 ((y_j - y_i) / (ISM_RANGE x y_i))^2)   (range term: ISM_RANGE 0 = off)
  smooth_i = sum w_ij c_j / sum w_ij
The range term keeps shading edges whose contrast is well above the noise (contact shadows, corners).
Blend: ISM_MODE=noisy (default): weight = clip((local noise - ISM_T0) / (ISM_T1 - ISM_T0), 0, 1), local noise
= |y - box3(y)| / box3(y) (5x5 mean), so islands OIDN already cleaned are not touched;
ISM_MODE=all: weight 1 on every island texel (the whole sheet is smoothed).
Margin texels next to an island are refreshed from the island's smoothed edge (ISM_MARGIN rounds).

UV islands: faces joined across an edge whose two ends have the same UV on both sides (vectorised).
Island id per texel: Python rasterisation for small meshes, a 1-sample Cycles EMIT bake of the island id
(face attribute, margin 0) for big ones (ISM_BAKE_IDS=auto: > 300 000 faces).

Run: blender -b <prebake_combined.blend> --python island_smooth.py -- <object> <uv_layer> <dn_exr> [<dn_exr> ...]
     (in place; tile number from the file name, <name>.<tile>.exr)
Env: ISM_MODE (noisy), ISM_SIGMA (2.0), ISM_RADIUS (2.5 x sigma), ISM_RANGE (0), ISM_T0 (0.02), ISM_T1 (0.06),
     ISM_MARGIN (4), ISM_BAKE_IDS (auto)"""
import bpy, sys, os, json, time, tempfile
import numpy as np

args = sys.argv[sys.argv.index('--') + 1:]
obj_name, uv_name, paths = args[0], args[1], args[2:]
MODE = os.environ.get('ISM_MODE', 'noisy')
SIGMA = float(os.environ.get('ISM_SIGMA', '2.0'))
RADIUS = int(round(float(os.environ.get('ISM_RADIUS', str(2.5 * SIGMA)))))
RANGE = float(os.environ.get('ISM_RANGE', '0'))
T0, T1 = float(os.environ.get('ISM_T0', '0.02')), float(os.environ.get('ISM_T1', '0.06'))
MARGIN = int(os.environ.get('ISM_MARGIN', '4'))
t_start = time.perf_counter()
obj = bpy.data.objects[obj_name]
me = obj.data
nf, nl = len(me.polygons), len(me.loops)
ls = np.empty(nf, np.int64); me.polygons.foreach_get('loop_start', ls)
lt = np.empty(nf, np.int64); me.polygons.foreach_get('loop_total', lt)
lv = np.empty(nl, np.int64); me.loops.foreach_get('vertex_index', lv)
uv = np.empty(nl * 2, np.float32); me.uv_layers[uv_name].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
face_of_loop = np.repeat(np.arange(nf), lt)
nxt = np.arange(nl) + 1
nxt[ls + lt - 1] = ls                                         # next loop in the same face

# ---- UV islands (edge with identical vertices and identical UVs on both faces -> same island)
q = np.round(uv * 2 ** 20).astype(np.int64)
a, b = lv, lv[nxt]
swap = a > b
va, vb = np.where(swap, b, a), np.where(swap, a, b)
ua = np.where(swap[:, None], q[nxt], q); ub = np.where(swap[:, None], q, q[nxt])
key = np.stack([va, vb, ua[:, 0], ua[:, 1], ub[:, 0], ub[:, 1]], 1)
order = np.lexsort(key.T[::-1])
ks = key[order]
same = np.all(ks[1:] == ks[:-1], 1)
fa, fb = face_of_loop[order[:-1][same]], face_of_loop[order[1:][same]]
lab = np.arange(nf)
for _ in range(200):                                          # min-label propagation + pointer jumping
    m = np.minimum(lab[fa], lab[fb])
    old = lab.copy()
    np.minimum.at(lab, fa, m); np.minimum.at(lab, fb, m)
    for _ in range(4):
        lab = lab[lab]
    if np.array_equal(lab, old):
        break
_, isl = np.unique(lab, return_inverse=True)
n_isl = int(isl.max()) + 1
t_isl = time.perf_counter() - t_start

# ---- island id per texel
tiles = sorted({int(p.rsplit('.', 2)[-2]) for p in paths})
cx = np.add.reduceat(uv[:, 0], ls) / lt; cy = np.add.reduceat(uv[:, 1], ls) / lt
ftile = 1001 + np.floor(cx).astype(int) + 10 * np.floor(cy).astype(int)


def size_of(p):
    im = bpy.data.images.load(p); s = tuple(im.size); bpy.data.images.remove(im); return s


SIZES = {int(p.rsplit('.', 2)[-2]): size_of(p) for p in paths}
use_bake = os.environ.get('ISM_BAKE_IDS', 'auto')
use_bake = (nf > 300_000) if use_bake == 'auto' else use_bake == '1'


def raster_ids(tile, w, h):
    ids = np.full((h, w), -1, np.int32)
    ox, oy = (tile - 1001) % 10, (tile - 1001) // 10
    for f in np.nonzero(ftile == tile)[0]:
        s, n = ls[f], lt[f]
        P = (uv[s:s + n] - (ox, oy)) * (w, h)
        for t in range(1, n - 1):
            (ax, ay), (bx, by), (qx, qy) = P[0], P[t], P[t + 1]
            x0, y0 = max(int(np.floor(min(ax, bx, qx))), 0), max(int(np.floor(min(ay, by, qy))), 0)
            x1, y1 = min(int(np.ceil(max(ax, bx, qx))), w), min(int(np.ceil(max(ay, by, qy))), h)
            if x1 <= x0 or y1 <= y0:
                continue
            d = (by - qy) * (ax - qx) + (qx - bx) * (ay - qy)
            if abs(d) < 1e-12:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]; px = xx + .5; py = yy + .5
            l1 = ((by - qy) * (px - qx) + (qx - bx) * (py - qy)) / d
            l2 = ((qy - ay) * (px - qx) + (ax - qx) * (py - qy)) / d
            ins = (l1 >= -1e-6) & (l2 >= -1e-6) & (1 - l1 - l2 >= -1e-6)
            ids[y0:y1, x0:x1][ins] = isl[f]
    return ids


def bake_ids():
    """island id + 1 as an emission colour (R), baked with margin 0 on a float UDIM image"""
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.samples = 1
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    att = me.attributes.new('_ism_id', 'FLOAT_COLOR', 'FACE')
    col = np.zeros((nf, 4), np.float32); col[:, 0] = isl + 1; col[:, 3] = 1
    att.data.foreach_set('color', col.ravel())
    w, h = SIZES[tiles[0]]
    img = bpy.data.images.new('_ism_ids', w, h, float_buffer=True, alpha=False, tiled=True)
    img.colorspace_settings.name = 'Non-Color'
    for t in tiles:
        if t != 1001:
            img.tiles.new(t)
    for t in img.tiles:
        img.tiles.active = t
        with bpy.context.temp_override(edit_image=img):
            bpy.ops.image.tile_fill(color=(0, 0, 0, 1), width=w, height=h, float=True, alpha=False)
    if 1001 not in tiles:
        raise SystemExit('island ids by bake need tile 1001 among the sheets')
    mat = bpy.data.materials.new('_ism_mat'); mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    an = nt.nodes.new('ShaderNodeAttribute'); an.attribute_name = '_ism_id'
    em = nt.nodes.new('ShaderNodeEmission'); out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(an.outputs['Color'], em.inputs['Color']); nt.links.new(em.outputs[0], out.inputs['Surface'])
    tn = nt.nodes.new('ShaderNodeTexImage'); tn.image = img; nt.nodes.active = tn
    keep = [s.material for s in obj.material_slots]
    for s in obj.material_slots:
        s.material = mat
    me.uv_layers.active = me.uv_layers[uv_name]
    for o in sc.objects:
        o.select_set(False)
        if o is not obj and o.type == 'MESH':
            o.hide_render = True
    obj.hide_render = False
    obj.select_set(True); bpy.context.view_layer.objects.active = obj
    bk = sc.render.bake
    bk.target = 'IMAGE_TEXTURES'; bk.use_clear = False; bk.margin = 0; bk.use_selected_to_active = False
    tb = time.perf_counter()
    bpy.ops.object.bake(type='EMIT')
    d = tempfile.mkdtemp()
    img.filepath_raw = os.path.join(d, 'ids.<UDIM>.exr'); img.file_format = 'OPEN_EXR'; img.save()
    res = {}
    for t in tiles:
        im = bpy.data.images.load(os.path.join(d, f'ids.{t}.exr'))
        a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
        res[t] = np.rint(a.reshape(h, w, 4)[..., 0]).astype(np.int32) - 1
        bpy.data.images.remove(im); os.remove(os.path.join(d, f'ids.{t}.exr'))
    os.rmdir(d)
    for s, m in zip(obj.material_slots, keep):
        s.material = m
    return res, time.perf_counter() - tb


t_ids = time.perf_counter()
# island id maps depend only on the mesh UV and the sheet size: cached by that hash (ISM_IDS_CACHE dir)
import hashlib
hk = hashlib.sha1()
for arr in (uv, ls, lt, lv):
    hk.update(np.ascontiguousarray(arr).tobytes())
hk.update(json.dumps(sorted(SIZES.items())).encode())
CACHE = os.environ.get('ISM_IDS_CACHE')
cfile = os.path.join(CACHE, f'{obj_name}_{hk.hexdigest()[:16]}.npz') if CACHE else None
ids_from = 'bake' if use_bake else 'raster'
if cfile and os.path.exists(cfile):
    z = np.load(cfile); ID = {int(k): z[k] for k in z.files}; ids_from = 'cache'
    if not all(t in ID for t in tiles):
        ID = None
else:
    ID = None
if ID is None:
    if use_bake:
        ID, t_bake = bake_ids()
    else:
        ID = {t: raster_ids(t, *SIZES[t]) for t in tiles}
    if cfile:
        os.makedirs(CACHE, exist_ok=True)
        np.savez_compressed(cfile + '.tmp.npz', **{str(t): v for t, v in ID.items()})
        os.replace(cfile + '.tmp.npz', cfile)
if os.environ.get('ISM_SAVE_IDS'):
    np.savez_compressed(os.environ['ISM_SAVE_IDS'], **{str(t): v for t, v in ID.items()})
t_ids = time.perf_counter() - t_ids


def box(x, r):
    if r <= 0:
        return x
    k = 2 * r + 1
    pad = [(r + 1, r), (r + 1, r)] + [(0, 0)] * (x.ndim - 2)
    c = np.cumsum(np.cumsum(np.pad(x, pad), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def island_filter(rgb, ids, guide=None):
    """same-island Gaussian over the offsets within RADIUS; with a guide (luminance of a first,
    plain same-island pass) the range term keeps edges of the denoised shading, not of the noise"""
    lum = guide
    inside = ids >= 0
    acc = np.zeros_like(rgb); wsum = np.zeros(ids.shape, np.float32)
    R = RADIUS
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            if dx * dx + dy * dy > R * R + R:
                continue
            g = np.exp(-(dx * dx + dy * dy) / (2 * SIGMA * SIGMA))
            sid = np.roll(ids, (dy, dx), (0, 1))
            w = (sid == ids) & inside
            w = w.astype(np.float32) * g
            sc = np.roll(rgb, (dy, dx), (0, 1))
            if lum is not None:
                sl = np.roll(lum, (dy, dx), (0, 1))
                w *= np.exp(-0.5 * ((sl - lum) / np.maximum(RANGE * lum, 1e-4)) ** 2)
            acc += sc * w[..., None]; wsum += w
    return acc / np.maximum(wsum, 1e-8)[..., None]


stats = {}
for p in paths:
    tile = int(p.rsplit('.', 2)[-2])
    im = bpy.data.images.load(p)
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, 4)
    rgb = a[..., :3].copy()
    ids = ID[tile]
    inside = ids >= 0
    tf = time.perf_counter()
    sm = island_filter(rgb, ids)
    if RANGE > 0:                                             # edge-aware second pass, guided by the first
        sm = island_filter(rgb, ids, guide=sm.mean(2))
    if MODE == 'all':
        wgt = inside.astype(np.float32)
    else:
        lum = rgb.mean(2)
        m = inside.astype(np.float32)
        b3 = np.zeros_like(lum); c3 = np.zeros_like(lum)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                k = (np.roll(ids, (dy, dx), (0, 1)) == ids) & inside
                b3 += np.roll(lum, (dy, dx), (0, 1)) * k; c3 += k
        b3 = b3 / np.maximum(c3, 1)
        nz = np.abs(lum - b3) / np.maximum(b3, 1e-4) * m
        loc = box(nz, 2) / np.maximum(box(m, 2), 1e-6)
        wgt = np.clip((loc - T0) / (T1 - T0), 0, 1) * m
    out = rgb * (1 - wgt[..., None]) + sm * wgt[..., None]
    # margin texels next to an island: grown from the smoothed island texels
    if MARGIN:
        v = np.where(inside[..., None], out, 0); k = inside.copy()
        for _ in range(MARGIN):
            acc = np.zeros_like(v); cnt = np.zeros(k.shape + (1,), np.float32)
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                kk = np.roll(k, (dy, dx), (0, 1))[..., None]; acc += np.roll(v, (dy, dx), (0, 1)) * kk; cnt += kk
            g = (~k) & (cnt[..., 0] > 0)
            v[g] = acc[g] / cnt[g]; k |= g
        out[k & ~inside] = v[k & ~inside]
    a[..., :3] = out
    im.pixels.foreach_set(a.ravel()); im.update()
    sc = bpy.context.scene; f = sc.render.image_settings
    f.file_format = 'OPEN_EXR'; f.color_depth = '32'; f.color_mode = 'RGB'; f.exr_codec = 'ZIP'
    im.save_render(p + '.ism.exr', scene=sc)
    bpy.data.images.remove(im)
    os.replace(p + '.ism.exr', p)
    stats[tile] = {'texels_weighted': int((wgt > 0).sum()), 'face_texels': int(inside.sum()),
                   'mean_weight': round(float(wgt[inside].mean()) if inside.any() else 0, 3),
                   'filter_s': round(time.perf_counter() - tf, 1)}
print('ISLAND_SMOOTH', obj_name, json.dumps({'mode': MODE, 'sigma': SIGMA, 'radius': RADIUS, 'range': RANGE,
                                              't0': T0, 't1': T1, 'islands': n_isl, 'ids': ids_from,
                                              'islands_s': round(t_isl, 1), 'ids_s': round(t_ids, 1), 'tiles': stats,
                                              'sec': round(time.perf_counter() - t_start, 1)}), flush=True)
