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
Island id per texel: vectorised rasterisation of the texels each triangle overlaps (the bake's coverage);
ISM_BAKE_IDS=1: a 1-sample Cycles EMIT bake of the island id (face attribute, margin 0) instead.

Run: blender -b <prebake_combined.blend> --python island_smooth.py -- <object> <uv_layer> <dn_exr> [<dn_exr> ...]
     (in place; tile number from the file name, <name>.<tile>.exr)
Env: ISM_MODE (noisy), ISM_SIGMA (2.0), ISM_RADIUS (2.5 x sigma), ISM_RANGE (0), ISM_T0 (0.02), ISM_T1 (0.06),
     ISM_MARGIN (4), ISM_BAKE_IDS (auto), ISM_SELECT (all | narrow), ISM_NARROW_PX (6), ISM_EDGE_LOG (0 = off)"""
import bpy, sys, os, json, time, tempfile
from zipfile import BadZipFile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from island_rim import repair_bright_rims
from texel_flood import grow_neighbours

args = sys.argv[sys.argv.index('--') + 1:]
obj_name, uv_name, paths = args[0], args[1], args[2:]
MODE = os.environ.get('ISM_MODE', 'noisy')
SIGMA = float(os.environ.get('ISM_SIGMA', '2.0'))
RADIUS = int(round(float(os.environ.get('ISM_RADIUS', str(2.5 * SIGMA)))))
RANGE = float(os.environ.get('ISM_RANGE', '0'))
T0, T1 = float(os.environ.get('ISM_T0', '0.02')), float(os.environ.get('ISM_T1', '0.06'))
MARGIN = int(os.environ.get('ISM_MARGIN', '4'))
SEAM = os.environ.get('ISM_SEAM', '0') == '1'
t_start = time.perf_counter()


def _cpus():
    """CPU quota of this container (cgroup cpu.max), else the CPUs this process may run on."""
    try:
        q, period = open('/sys/fs/cgroup/cpu.max').read().split()
        if q != 'max':
            return max(1, int(int(q) / int(period)))
    except (OSError, ValueError):
        pass
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)


# ISM_THREADS: threads for the id raster (one sheet each) and the blur (one block of texels each). numpy drops
# the GIL in the array work, and every thread writes its own sheet / texels, so the result is the same bits.
THREADS = max(1, int(os.environ.get('ISM_THREADS', '0')) or min(_cpus(), 8))


def _free_gb():
    """Memory this process may still take (GB): the tightest cgroup limit up its tree (memory.max) minus what that
    cgroup holds now (the pod's 28 GiB in production), else MemAvailable."""
    best = None
    try:
        parts = [p for p in open('/proc/self/cgroup').read().strip().split('::', 1)[1].split('/') if p]
        for i in range(len(parts), -1, -1):
            d = os.path.join('/sys/fs/cgroup', *parts[:i])
            try:
                lim = open(os.path.join(d, 'memory.max')).read().strip()
                if lim != 'max':
                    free = int(lim) - int(open(os.path.join(d, 'memory.current')).read())
                    best = free if best is None else min(best, free)
            except (OSError, ValueError):
                continue
    except (OSError, IndexError):
        pass
    if best is not None:
        return best / 1e9
    try:
        return int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1]) / 1e6
    except (OSError, StopIteration, ValueError):
        return 4.0


def mem(tag):
    """resident / peak memory (GB) at a step: where a heavy floorplan peaks"""
    try:
        st = dict(l.split(':', 1) for l in open('/proc/self/status') if l.startswith(('VmRSS', 'VmHWM')))
        print('ISM_MEM', tag, {k: round(int(v.split()[0]) / 1048576, 2) for k, v in st.items()}, flush=True)
    except OSError:
        pass


mem('open')
obj = bpy.data.objects[obj_name]
me = obj.data
nf, nl = len(me.polygons), len(me.loops)
ls = np.empty(nf, np.int64); me.polygons.foreach_get('loop_start', ls)
lt = np.empty(nf, np.int64); me.polygons.foreach_get('loop_total', lt)
lv = np.empty(nl, np.int64); me.loops.foreach_get('vertex_index', lv)
uv = np.empty(nl * 2, np.float32); me.uv_layers[uv_name].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)

# ---- UV islands (edge with identical vertices and identical UVs on both faces -> same island)
def island_labels():
    # One 64-bit hash per loop edge instead of a 6 x int64 key + lexsort: the 19 M-face office
    # (1p-kTB62TB6DyX4, 2026-11-25) needed several GB more than the open scene for the key, its sorted copy
    # and the sort order, hit the agent memory limit and only re-read the blend from disk for 45 min.
    # Equal hashes are checked against the full key, so a collision never joins two islands.
    q = np.round(uv * 2 ** 20).astype(np.int32)                  # UDIM u, v < 10: fits int32
    a, b = lv.astype(np.int32), lv[nxt].astype(np.int32)
    swap = a > b
    va, vb = np.where(swap, b, a), np.where(swap, a, b)
    del a, b
    qn = q[nxt]
    ua = np.where(swap[:, None], qn, q); ub = np.where(swap[:, None], q, qn)
    del q, qn, swap
    mul = np.uint64(0x9E3779B97F4A7C15)
    h = va.astype(np.uint64)
    for col in (vb, ua[:, 0], ua[:, 1], ub[:, 0], ub[:, 1]):
        h *= mul
        h ^= col.astype(np.int64).view(np.uint64)
        h ^= h >> np.uint64(29)
    order = np.argsort(h, kind='stable')
    hs = h[order]
    del h
    cand = np.flatnonzero(hs[1:] == hs[:-1])
    del hs
    i, j = order[cand], order[cand + 1]
    del order, cand
    same = (va[i] == va[j]) & (vb[i] == vb[j]) & np.all(ua[i] == ua[j], 1) & np.all(ub[i] == ub[j], 1)
    del va, vb, ua, ub
    fa, fb = face_of_loop[i[same]], face_of_loop[j[same]]
    del i, j, same
    lab = np.arange(nf)
    for _ in range(200):                                          # min-label propagation + pointer jumping
        m = np.minimum(lab[fa], lab[fb])
        old = lab.copy()
        np.minimum.at(lab, fa, m); np.minimum.at(lab, fb, m)
        for _ in range(4):
            lab = lab[lab]
        if np.array_equal(lab, old):
            break
    return np.unique(lab, return_inverse=True)[1]


# ---- island id per texel
tiles = sorted({int(p.rsplit('.', 2)[-2]) for p in paths})


def size_of(p):
    im = bpy.data.images.load(p); s = tuple(im.size); bpy.data.images.remove(im); return s


SIZES = {int(p.rsplit('.', 2)[-2]): size_of(p) for p in paths}
use_bake = os.environ.get('ISM_BAKE_IDS', 'auto')
# auto: the vectorised raster_ids for every mesh (residential: 0.006 % of the texels differ from the bake);
# ISM_BAKE_IDS=1 still bakes the ids with Cycles
use_bake = use_bake == '1'


def raster_ids(tile, w, h):
    """Island id per texel, as the lightmap bake covers texels: Blender 5.3 bakes every texel a triangle
    overlaps (conservative rasterisation), so a texel takes the island of a triangle (fan of each face) that
    overlaps its square; where triangles overlap, the later face wins. Vectorised by bounding box size.
    The Cycles id bake this replaces held 7 GB more than the open scene on the 5 M-face office (over 16 GB)
    and stalled at the agent memory limit (2026-11-23); texel centres only missed 5 % of the baked texels."""
    ids = np.full((h, w), -1, np.int32)
    faces = np.nonzero(ftile == tile)[0]
    if not len(faces):
        return ids
    ox, oy = (tile - 1001) % 10, (tile - 1001) // 10
    n = lt[faces] - 2                                         # fan triangles per face
    faces = faces[n > 0]; n = n[n > 0]
    tri_face = np.repeat(faces, n)
    k = np.arange(len(tri_face)) - np.repeat(np.cumsum(n) - n, n)   # triangle number inside its face
    first = ls[tri_face]
    # only this sheet's corners in float64 (was the whole UV layer per sheet: 0.9 GB on a 19 M-face office)
    a, b, c = ((uv[i].astype(np.float64) - (ox, oy)) * (w, h) for i in (first, first + 1 + k, first + 2 + k))
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    sgn = np.sign(d)
    # edges p -> q with the inside on the left (counter-clockwise after the sign)
    edges = [(a, b), (b, c), (c, a)]
    lo = np.floor(np.minimum(np.minimum(a, b), c)).astype(np.int64)
    hi = np.ceil(np.maximum(np.maximum(a, b), c)).astype(np.int64)
    lo = np.maximum(lo, 0); hi = np.minimum(hi, (w, h))
    size = hi - lo
    keep = (size[:, 0] > 0) & (size[:, 1] > 0) & (np.abs(d) >= 1e-12)
    order = np.flatnonzero(keep)                              # triangle order = face order (later wins)
    win = np.full(h * w, -1, np.int64)
    span = size[order].max(1)
    lower = 0
    for s in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        sel = order[(span > lower) & (span <= s)]
        lower = s
        if not len(sel):
            continue
        gy, gx = np.divmod(np.arange(s * s), s)
        step = max(1, (1 << 22) // (s * s))
        for c0 in range(0, len(sel), step):
            t = sel[c0:c0 + step]
            ok = (gx[None] < size[t, 0, None]) & (gy[None] < size[t, 1, None])
            ti, gi = np.nonzero(ok)
            tt = t[ti]
            x = lo[tt, 0] + gx[gi]; y = lo[tt, 1] + gy[gi]
            px, py = x + .5, y + .5
            ins = np.ones(len(tt), bool)
            for p, q in edges:
                ex, ey = (q[tt, 0] - p[tt, 0]) * sgn[tt], (q[tt, 1] - p[tt, 1]) * sgn[tt]
                # the edge function at the texel corner furthest inside: > 0 when the square reaches in
                e = ex * (py - p[tt, 1]) - ey * (px - p[tt, 0]) + 0.5 * (np.abs(ex) + np.abs(ey))
                ins &= e > 1e-9 * (np.abs(ex) + np.abs(ey))
            np.maximum.at(win, (y * w + x)[ins], tt[ins])
    hit = win >= 0
    ids.ravel()[hit] = isl[tri_face[win[hit]]]
    return ids


def use_bake_device(sc):
    """Same device rule as the lightmap bake (LM_DEVICE). Without a GPU, Cycles bakes on the CPU."""
    want = os.environ.get('LM_DEVICE', 'AUTO').upper()
    if want == 'CPU':
        sc.cycles.device = 'CPU'
        return 'CPU'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    kinds = ('OPTIX', 'CUDA') if want == 'AUTO' else (want,)
    for kind in kinds:
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == kind]
        if devs:
            for d in prefs.devices:
                d.use = d.type == kind
            sc.cycles.device = 'GPU'
            return kind
    sc.cycles.device = 'CPU'
    return 'CPU'


def bake_ids():
    """island id + 1 as an emission colour (R), baked with margin 0 on a float UDIM image"""
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    print('ISM_ID_BAKE_DEVICE', use_bake_device(sc), flush=True)
    sc.cycles.samples = 1
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    att = me.attributes.new('_ism_id', 'FLOAT_COLOR', 'FACE')
    col = np.zeros((nf, 4), np.float32); col[:, 0] = isl + 1; col[:, 3] = 1
    att.data.foreach_set('color', col.ravel())
    w, h = SIZES[tiles[0]]
    # all atlas tiles of the mesh, not only the sheets passed: one process per sheet (EB_ISM_PAR) reads
    # the ids of its tile from the cache the first (tile 1001) process wrote
    bake_tiles = sorted(set(ftile.tolist()) | set(tiles))
    if 1001 not in tiles:
        raise SystemExit('island ids by bake need tile 1001 among the sheets')
    mat = bpy.data.materials.new('_ism_mat'); mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    an = nt.nodes.new('ShaderNodeAttribute'); an.attribute_name = '_ism_id'
    em = nt.nodes.new('ShaderNodeEmission'); out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(an.outputs['Color'], em.inputs['Color']); nt.links.new(em.outputs[0], out.inputs['Surface'])
    tn = nt.nodes.new('ShaderNodeTexImage'); nt.nodes.active = tn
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
    # ISM_ID_TILES_PER_BAKE tiles per bake call (default 2): one float image over all 22 sheets (front + back)
    # of an 11-page dev floorplan held ~18 GB and stalled for 55 min (2026-11-19). A face is baked only into
    # the tile its UV lies in, so the groups give the same ids.
    per_bake = max(1, int(os.environ.get('ISM_ID_TILES_PER_BAKE', '2')))
    res = {}
    d = tempfile.mkdtemp()
    for g0 in range(0, len(bake_tiles), per_bake):
        group = bake_tiles[g0:g0 + per_bake]
        img = bpy.data.images.new('_ism_ids', w, h, float_buffer=True, alpha=False, tiled=True)
        img.colorspace_settings.name = 'Non-Color'
        img.tiles[0].number = group[0]
        for t in group[1:]:
            img.tiles.new(t)
        for t in img.tiles:
            img.tiles.active = t
            with bpy.context.temp_override(edit_image=img):
                bpy.ops.image.tile_fill(color=(0, 0, 0, 1), width=w, height=h, float=True, alpha=False)
        tn.image = img
        mem(f'ids_before_bake_{group[0]}')
        bpy.ops.object.bake(type='EMIT')
        mem(f'ids_after_bake_{group[0]}')
        img.filepath_raw = os.path.join(d, 'ids.<UDIM>.exr'); img.file_format = 'OPEN_EXR'; img.save()
        bpy.data.images.remove(img)
        for t in group:
            im = bpy.data.images.load(os.path.join(d, f'ids.{t}.exr'))
            a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
            res[t] = np.rint(a.reshape(h, w, 4)[..., 0]).astype(np.int32) - 1
            del a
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
hk.update(json.dumps(sorted(set(SIZES.values()))).encode())   # sheet size only: one id cache for any subset of sheets
hk.update(b'conservative-1')   # ids of texels the bake covers (raster_ids); caches of the old centre test differ
CACHE = os.environ.get('ISM_IDS_CACHE')
cfile = os.path.join(CACHE, f'{obj_name}_{hk.hexdigest()[:16]}.npz') if CACHE else None
ids_from = 'bake' if use_bake else 'raster'
ID = None
n_isl = None
if cfile and os.path.exists(cfile):
    try:
        with np.load(cfile) as z:
            cached = {int(k): z[k] for k in z.files if k.isdigit()}
            if all(t in cached and cached[t].shape == SIZES[t][::-1] for t in tiles):
                n_isl = int(z['island_count']) if 'island_count' in z else None
                ID, ids_from = cached, 'cache'
    except (OSError, ValueError, BadZipFile):
        pass
cache_needs_write = ID is None or n_isl is None
t_ids = time.perf_counter() - t_ids
t_isl = 0.0
if cache_needs_write or SEAM:
    start = time.perf_counter()
    face_of_loop = np.repeat(np.arange(nf), lt)
    nxt = np.arange(nl) + 1
    nxt[ls + lt - 1] = ls
    isl = island_labels()
    mem('island_labels')
    n_isl = int(isl.max()) + 1
    t_isl = time.perf_counter() - start

start = time.perf_counter()
if ID is None or SEAM:
    cx = np.add.reduceat(uv[:, 0], ls) / lt
    cy = np.add.reduceat(uv[:, 1], ls) / lt
    ftile = 1001 + np.floor(cx).astype(int) + 10 * np.floor(cy).astype(int)
if ID is None:
    if use_bake:
        ID, t_bake = bake_ids()
    else:
        from concurrent.futures import ThreadPoolExecutor
        # sheets rasterised at once: each holds 12 B per texel (winner + id), up to 0.5 GB of chunk arrays and about
        # 250 B per triangle; only as many as fit the free memory less 3 GB (the pod limit is 28 GiB, BDCG 24 sheets)
        tris = {t: int(np.maximum(lt[ftile == t] - 2, 0).sum()) for t in tiles}
        per_sheet = max(SIZES[t][0] * SIZES[t][1] * 12 + 5e8 + tris[t] * 250 for t in tiles) / 1e9
        free = _free_gb()
        raster_threads = max(1, min(THREADS, len(tiles), int((free - 3.0) // per_sheet)))
        print('ISM_THREADS raster', raster_threads, 'of', THREADS, f'free {free:.1f} GB, {per_sheet:.2f} GB per sheet',
              flush=True)
        with ThreadPoolExecutor(raster_threads) as ex:
            ID = dict(zip(tiles, ex.map(lambda t: raster_ids(t, *SIZES[t]), tiles)))
        mem('raster_ids')
if cfile and cache_needs_write:
    os.makedirs(CACHE, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CACHE, suffix='.npz', delete=False) as tmp:
        tmp_path = tmp.name
        try:
            np.savez_compressed(tmp, island_count=n_isl, **{str(t): v for t, v in ID.items()})
            tmp.close()
            os.replace(tmp_path, cfile)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
if os.environ.get('ISM_SAVE_IDS'):
    np.savez_compressed(os.environ['ISM_SAVE_IDS'], **{str(t): v for t, v in ID.items()})
t_ids += time.perf_counter() - start
mem('ids')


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


def smooth_selected(rgb, ids, wgt, guide=None):
    """Apply the same-island filter in offset order, only where it contributes to the blend."""
    rows, cols = np.nonzero(wgt)
    out = rgb.copy()
    if not rows.size:
        return out

    radius = RADIUS
    # Match np.roll at the sheet edges and let each offset use a single flat index.
    labels = np.pad(ids, radius, mode='wrap')
    stride = labels.shape[1]
    labels = labels.ravel()
    pixels = np.pad(rgb, ((radius, radius), (radius, radius), (0, 0)), mode='wrap').reshape(-1, 3)
    guidance = None if guide is None else np.pad(guide, radius, mode='wrap').ravel()
    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            distance_squared = dx * dx + dy * dy
            if distance_squared <= radius * radius + radius:
                gaussian = np.exp(-distance_squared / (2 * SIGMA * SIGMA))
                offsets.append((dy * stride + dx, gaussian))

    # Batch centres so the accumulators and gathered neighbours fit in CPU cache; batches run on THREADS threads
    # (each writes only its own texels, the sum per texel keeps the offset order).
    def batch(start):
        y = rows[start:start + 65536]
        x = cols[start:start + 65536]
        centre = (y + radius) * stride + x + radius
        centre_label = labels[centre]
        if guidance is not None:
            centre_lum = guidance[centre]
            range_scale = np.maximum(RANGE * centre_lum, 1e-4)
        acc = np.zeros((y.size, 3), np.float32)
        wsum = np.zeros(y.size, np.float32)
        for offset, gaussian in offsets:
            neighbour = centre - offset
            weight = (labels[neighbour] == centre_label).astype(np.float32) * gaussian
            if guidance is not None:
                delta = (guidance[neighbour] - centre_lum) / range_scale
                weight *= np.exp(-0.5 * delta ** 2)
            acc += pixels[neighbour] * weight[:, None]
            wsum += weight
        smoothed = acc / np.maximum(wsum, 1e-8)[:, None]
        blend = wgt[y, x, None]
        out[y, x] = rgb[y, x] * (1 - blend) + smoothed * blend

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(batch, range(0, rows.size, 65536)))
    return out


def seam_pairs():
    """3D edges cut by a UV seam whose two faces lie in one plane (normals within ~8 deg):
    the light must be continuous across them, but each side was denoised / smoothed alone."""
    fn = np.empty(nf * 3, np.float32); me.polygons.foreach_get('normal', fn); fn = fn.reshape(-1, 3)
    # the islands of a split mesh do not share vertices: pair the edges by their 3D end points
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
    qc = np.round(co.reshape(-1, 3) / 1e-3).astype(np.int64)
    pa, pb = qc[lv], qc[lv[nxt]]
    lex_a = (pa[:, 0] * 1_000_003 + pa[:, 1]) * 1_000_033 + pa[:, 2]
    lex_b = (pb[:, 0] * 1_000_003 + pb[:, 1]) * 1_000_033 + pb[:, 2]
    s2 = lex_a > lex_b
    k2 = np.stack([np.where(s2, lex_b, lex_a), np.where(s2, lex_a, lex_b)], 1)
    o = np.lexsort(k2.T[::-1]); ks2 = k2[o]
    same_e = np.all(ks2[1:] == ks2[:-1], 1)
    i0, i1 = o[:-1][same_e], o[1:][same_e]                    # loop pairs on one 3D edge
    f0, f1 = face_of_loop[i0], face_of_loop[i1]
    u0a = np.where(s2[i0, None], uv[nxt[i0]], uv[i0]); u1a = np.where(s2[i1, None], uv[nxt[i1]], uv[i1])
    u0b = np.where(s2[i0, None], uv[i0], uv[nxt[i0]]); u1b = np.where(s2[i1, None], uv[i1], uv[nxt[i1]])
    seam = ((np.abs(u0a - u1a).max(1) > 1e-6) | (np.abs(u0b - u1b).max(1) > 1e-6)) \
        & (np.einsum('ij,ij->i', fn[f0], fn[f1]) > 0.99) & (isl[f0] != isl[f1])
    return i0[seam], i1[seam], f0[seam], f1[seam], s2


def stitch_seams(img_by_tile, inside_by_tile):
    """average the texels on both sides of each flat seam (0.5 texel inside each face), and
    blend the next texel row 3:1 towards that average, so the light runs on across the cut"""
    if not SEAM:
        return {}
    i0, i1, f0, f1, s2 = seam_pairs()
    st = {'seam_edges': int(len(i0)), 'diff_before': [], 'diff_after': []}
    # per side: endpoint UVs ordered by the 3D end point (same order on both sides)
    def ends(il):
        a_ = np.where(s2[il, None], uv[nxt[il]], uv[il]); b_ = np.where(s2[il, None], uv[il], uv[nxt[il]])
        return a_, b_
    A0, A1 = ends(i0); B0, B1 = ends(i1)
    C0 = np.stack([cx[f0], cy[f0]], 1); C1 = np.stack([cx[f1], cy[f1]], 1)
    for e in range(len(i0)):
        t0 = 1001 + int(np.floor(C0[e, 0])) + 10 * int(np.floor(C0[e, 1])); t1 = 1001 + int(np.floor(C1[e, 0])) + 10 * int(np.floor(C1[e, 1]))
        if t0 not in img_by_tile or t1 not in img_by_tile:
            continue
        I0, I1 = img_by_tile[t0], img_by_tile[t1]
        h, w = I0.shape[:2]
        o0 = np.array([(t0 - 1001) % 10, (t0 - 1001) // 10], np.float32); o1 = np.array([(t1 - 1001) % 10, (t1 - 1001) // 10], np.float32)
        p0a, p0b = (A0[e] - o0) * (w, h), (A1[e] - o0) * (w, h)
        p1a, p1b = (B0[e] - o1) * (w, h), (B1[e] - o1) * (w, h)
        n = int(max(np.linalg.norm(p0b - p0a), np.linalg.norm(p1b - p1a), 2))
        t = (np.arange(n) + 0.5)[:, None] / n
        q0 = p0a + (p0b - p0a) * t; q1 = p1a + (p1b - p1a) * t
        def inward(q, c, d):
            v = (c - o0 if q is q0 else c - o1) * (w, h) - q
            return q + v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6) * d
        c0 = np.broadcast_to(C0[e], q0.shape); c1 = np.broadcast_to(C1[e], q1.shape)
        rows = []
        for d in (0.5, 1.5):
            a_ = np.clip(inward(q0, c0, d).astype(int), 0, (w - 1, h - 1)); b_ = np.clip(inward(q1, c1, d).astype(int), 0, (w - 1, h - 1))
            rows.append((a_, b_))
        (a1, b1), (a2, b2) = rows
        ok = inside_by_tile[t0][a1[:, 1], a1[:, 0]] & inside_by_tile[t1][b1[:, 1], b1[:, 0]]
        if not ok.any():
            continue
        a1, b1, a2, b2 = a1[ok], b1[ok], a2[ok], b2[ok]
        va_, vb_ = I0[a1[:, 1], a1[:, 0]].copy(), I1[b1[:, 1], b1[:, 0]].copy()
        avg = (va_ + vb_) / 2
        st['diff_before'].append(float(np.mean(np.abs(va_ - vb_).mean(1) / np.maximum(avg.mean(1), 1e-4))))
        I0[a1[:, 1], a1[:, 0]] = avg; I1[b1[:, 1], b1[:, 0]] = avg
        I0[a2[:, 1], a2[:, 0]] = 0.75 * I0[a2[:, 1], a2[:, 0]] + 0.25 * avg
        I1[b2[:, 1], b2[:, 0]] = 0.75 * I1[b2[:, 1], b2[:, 0]] + 0.25 * avg
        st['diff_after'].append(float(np.mean(np.abs(I0[a1[:, 1], a1[:, 0]] - I1[b1[:, 1], b1[:, 0]]).mean(1) / np.maximum(avg.mean(1), 1e-4))))
    for k in ('diff_before', 'diff_after'):
        st[k] = round(float(np.median(st[k])), 4) if st[k] else None
    return st


SELECT = os.environ.get('ISM_SELECT', 'all')
NARROW_PX = int(os.environ.get('ISM_NARROW_PX', '6'))
EDGE_LOG = float(os.environ.get('ISM_EDGE_LOG', '0'))


def select_mask(rgb, ids, inside):
    """ISM_SELECT=narrow: only islands whose half width (largest distance to the island border, 4-neighbour
    erosion steps) is at most ISM_NARROW_PX texels: the narrow strips OIDN leaves noisy; big walls and floors
    keep the OIDN result. ISM_EDGE_LOG > 0: no smoothing within 2 texels of a shading edge (log light contrast
    across 4 texels of the same island above it: contact shadows, wall / ceiling corners, window shadows).
    The noise measure of ISM_MODE=noisy alone also fires on such edges (lp1 space sheet, T0/T1 0.006/0.02:
    84 % of the shading-edge texels weighted)."""
    keep = inside.astype(np.float32)
    if SELECT == 'narrow':
        cur = inside.copy(); level = np.zeros(ids.shape, np.int32)
        for k in range(1, NARROW_PX + 2):
            nxt_ = cur.copy()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt_ &= np.roll(cur, (dy, dx), (0, 1)) & (np.roll(ids, (dy, dx), (0, 1)) == ids)
            cur = nxt_; level[cur] = k
            if not cur.any():
                break
        hw = np.zeros(int(ids.max()) + 1, np.int32)
        np.maximum.at(hw, ids[inside], level[inside])
        keep *= (hw[np.maximum(ids, 0)] <= NARROW_PX)
    if EDGE_LOG > 0:
        L = np.log(np.maximum(rgb.mean(2), 1e-4))
        e = np.zeros(ids.shape, bool)
        for ax in (0, 1):
            ok = (np.roll(ids, 2, ax) == ids) & (np.roll(ids, -2, ax) == ids) & inside
            e |= ok & (np.abs(np.roll(L, 2, ax) - np.roll(L, -2, ax)) > EDGE_LOG)
        for _ in range(2):
            g = e.copy()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                g |= np.roll(e, (dy, dx), (0, 1))
            e = g
        keep *= ~e
    return keep


stats = {}
imgs, insides, handles = {}, {}, {}
def save_tile(p, im, a, out, inside):
    # margin texels next to an island: grown from the smoothed island texels
    if MARGIN:
        v = np.where(inside[..., None], out, 0); k = inside.copy()
        grow_neighbours(v, k, MARGIN)
        margin = k & ~inside
        out[margin] = v[margin]
    a[..., :3] = out
    im.pixels.foreach_set(a.ravel()); im.update()
    sc = bpy.context.scene; f = sc.render.image_settings
    f.file_format = 'OPEN_EXR'; f.color_depth = '32'; f.color_mode = 'RGB'; f.exr_codec = 'ZIP'
    im.save_render(p + '.ism.exr', scene=sc)
    bpy.data.images.remove(im)


for p in paths:
    tile = int(p.rsplit('.', 2)[-2])
    im = bpy.data.images.load(p)
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, 4)
    rgb = a[..., :3].copy()
    ids = ID[tile]
    inside = ids >= 0
    tf = time.perf_counter()
    if MODE == 'none':                                        # seams / margin only
        out = rgb
        stats[tile] = {'texels_weighted': 0, 'face_texels': int(inside.sum())}
    else:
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
        if SELECT == 'narrow' or EDGE_LOG > 0:
            wgt = wgt * select_mask(rgb, ids, inside)
        if MODE == 'noisy' and np.isfinite(wgt).all() and np.isfinite(rgb).all():
            guide = None
            if RANGE > 0 and wgt.any():
                # Follow the same two-pass filter without gathering the final pass at unweighted texels.
                guide = smooth_selected(rgb, ids, inside.astype(np.float32)).mean(2)
            out = smooth_selected(rgb, ids, wgt, guide)
        else:
            sm = island_filter(rgb, ids)
            if RANGE > 0:                                         # edge-aware second pass, guided by the first
                sm = island_filter(rgb, ids, guide=sm.mean(2))
            out = rgb * (1 - wgt[..., None]) + sm * wgt[..., None]
        stats[tile] = {'texels_weighted': int((wgt > 0).sum()), 'face_texels': int(inside.sum()),
                       'mean_weight': round(float(wgt[inside].mean()) if inside.any() else 0, 3),
                       'filter_s': round(time.perf_counter() - tf, 1)}
        if obj_name == 'Furniture_High':
            stats[tile]['bright_rim_texels'] = repair_bright_rims(out, ids)
    if SEAM:
        imgs[tile], insides[tile], handles[tile] = out, inside, (p, im, a)
    else:
        save_tile(p, im, a, out, inside)
        del a, rgb, out
    mem(f'sheet_{tile}')

seam_st = {}
if SEAM:
    ts = time.perf_counter()
    seam_st = stitch_seams(imgs, insides)
    if seam_st:
        seam_st['sec'] = round(time.perf_counter() - ts, 1)
    for tile, (p, im, a) in handles.items():
        save_tile(p, im, a, imgs[tile], insides[tile])
# Publish only after every sheet has been processed successfully.
for p in paths:
    os.replace(p + '.ism.exr', p)
print('ISLAND_SMOOTH', obj_name, json.dumps({'mode': MODE, 'sigma': SIGMA, 'radius': RADIUS, 'range': RANGE,
                                              't0': T0, 't1': T1, 'islands': n_isl, 'ids': ids_from,
                                              'islands_s': round(t_isl, 1), 'ids_s': round(t_ids, 1), 'tiles': stats,
                                              'seams': seam_st, 'sec': round(time.perf_counter() - t_start, 1)}), flush=True)
