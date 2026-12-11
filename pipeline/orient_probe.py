"""Root fix for black inside-out parts, one-sided final bake.

A cheap two-sided PROBE bake (4 spp, 256 px tiles) of a temporary copy measures how
much light each side of every face gets. Faces are grouped into consistently wound
regions (orient_parts.parts(consistent=True)); a region whose back side is clearly
brighter than its front is wound the wrong way and gets its faces reversed. The final
bake then shades the right side with ONE pass.

Ray tests were tried first (orient_parts.decide): self-enclosure found 49 % of the
inside-out area at 4 % wrong flips; a sofa back cushion is closed on both sides
(cushion interior / 20 cm gap to the backrest), so geometry alone cannot tell.
"""
import contextlib
import time
import bpy
import numpy as np

PROBE_PX = int(__import__('os').environ.get('LM_PROBE_PX', 256))
PROBE_SPP = 4
B_ROWS = 3
FLIP_GAP = 0.002
_SOURCE = {}   # mesh pointer -> layers of that mesh read once (source_arrays)


def _mem(tag):
    try:
        st = dict(l.split(':', 1) for l in open('/proc/self/status') if l.startswith(('VmRSS', 'VmHWM')))
        print('MEM', 'orient_probe', tag, {k: round(int(v.split()[0]) / 1048576, 2) for k, v in st.items()}, flush=True)
    except OSError:
        pass


def _trim():
    """Give freed heap back to the system between group bakes (glibc keeps it otherwise)."""
    try:
        import ctypes
        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _release(me):
    """Reading a big layer through RNA (foreach_get on UVs, corner normals) un-shares it from the evaluated
    copy: Blender then holds it twice until the object is evaluated again. 1 M faces copied out of a 20 M-face
    office mesh left +2.4 GB that way; a re-evaluation gives it back (measured, 2026-11-24)."""
    for o in bpy.data.objects:
        if o.data is me:
            o.update_tag()
    bpy.context.view_layer.update()
    _trim()


def _face_uv(me, uvname):
    nf = len(me.polygons)
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[uvname].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    ls = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
    return np.add.reduceat(uv[:, 0], ls) / lt, np.add.reduceat(uv[:, 1], ls) / lt


@contextlib.contextmanager
def source_arrays(me):
    """Inside the block, _copy reads each layer of me once and keeps the numpy copy for the next copies.
    A heavy furniture mesh is copied 3 times per orient group and twice per atlas page; every copy read all
    of its layers again (corner normals included) and re-evaluated the mesh (_release). me must not change
    inside the block."""
    key = me.as_pointer()
    _SOURCE[key] = {}
    try:
        yield
    finally:
        held = _SOURCE.pop(key, {})
        print('SOURCE_ARRAYS', len(held), 'layers', round(sum(a.nbytes for a in held.values()) / 2 ** 30, 2), 'GB',
              flush=True)
        held.clear()
        _trim()


def _copy(me, sel, uvname, name, back, attrs=False, flip=None):
    """Copy of the faces sel (indices). back=True: flipped, FLIP_GAP behind the surface, its bake UV B_ROWS UDIM
    rows up (the back side of those faces). back=False: the faces as they are (front side, or a shadow caster).
    flip (default: back) reverses the winding only, as Mesh.flip_normals() would.
    attrs=True also carries the other point / face / corner attributes (colour attributes a material reads).
    Built with foreach_get/set on the selected faces only: a full me.copy() of a 5 M-face office mesh plus a
    bmesh delete costs several GB. Inside source_arrays(me) the layers of me are read only once.
    The corner normals of an unflipped copy go in as free custom normals (a float 'custom_normal' corner
    attribute): exactly the source's, where normals_split_custom_set() re-encoded them (up to 0.8 deg off) and
    took 77 % of a copy (5.5 s per 1 M faces, BDCG 2026-12-03). A flipped copy keeps split normals plus
    flip_normals(), see below."""
    flip = back if flip is None else flip
    nf, nl, nv = len(me.polygons), len(me.loops), len(me.vertices)
    held = _SOURCE.get(me.as_pointer())
    read_now = []

    def layer(key, coll, field, n, dt, width=1):
        if held is not None and key in held:
            return held[key]
        buf = np.empty(n * width, dt)
        coll.foreach_get(field, buf)
        if width > 1:
            buf = buf.reshape(n, width)
        if held is not None:
            held[key] = buf
        read_now.append(key)
        return buf

    ls = layer('loop_start', me.polygons, 'loop_start', nf, np.int32)
    lt = layer('loop_total', me.polygons, 'loop_total', nf, np.int32)
    tots = lt[sel]
    offs = np.cumsum(tots) - tots
    lidx = np.arange(int(tots.sum())) - np.repeat(offs, tots) + np.repeat(ls[sel], tots)
    del ls, lt
    lv = layer('vertex_index', me.loops, 'vertex_index', nl, np.int32)
    uverts, inv = np.unique(lv[lidx], return_inverse=True)
    del lv
    co = layer('co', me.vertices, 'co', nv, np.float32, 3)[uverts]
    if back:
        co = co - layer('normal', me.vertices, 'normal', nv, np.float32, 3)[uverts] * FLIP_GAP
    dme = bpy.data.meshes.new(name)
    dme.vertices.add(len(uverts)); dme.vertices.foreach_set('co', co.ravel())
    dme.loops.add(len(lidx)); dme.loops.foreach_set('vertex_index', inv.astype(np.int32).ravel())
    dme.polygons.add(len(sel)); dme.polygons.foreach_set('loop_start', offs.astype(np.int32))
    dme.polygons.foreach_set('material_index', layer('material_index', me.polygons, 'material_index', nf, np.int32)[sel])
    dme.polygons.foreach_set('use_smooth', layer('use_smooth', me.polygons, 'use_smooth', nf, bool)[sel])
    for m in me.materials:
        dme.materials.append(m)
    for uv_layer in me.uv_layers:
        uv = layer('uv:' + uv_layer.name, uv_layer.data, 'uv', nl, np.float32, 2)[lidx]
        if back and uv_layer.name == uvname:
            uv[:, 1] += B_ROWS
        dme.uv_layers.new(name=uv_layer.name).data.foreach_set('uv', uv.ravel())
    if attrs:
        import orient_parts
        index = {'POINT': uverts, 'FACE': sel, 'CORNER': lidx}
        for a in list(me.attributes):
            if (a.name.startswith('.') or a.domain not in index or a.name in dme.attributes
                    or a.name in ('position', 'custom_normal') or a.data_type not in orient_parts.CORNER_FIELD):
                continue
            field, width, dt = orient_parts.CORNER_FIELD[a.data_type]
            n = nv if a.domain == 'POINT' else nf if a.domain == 'FACE' else nl
            buf = layer(f'attr:{a.domain}:{a.data_type}:{a.name}', a.data, field, n, dt, width).reshape(n, width)
            dme.attributes.new(a.name, a.data_type, a.domain).data.foreach_set(field, buf[index[a.domain]].ravel())
            del buf
    dme.update(calc_edges=True)
    # the mesh's own corner normals (custom normals), as the old full me.copy() carried them:
    # without them the copy shades with plain vertex normals and the back side reads other light
    cn = layer('corner_normals', me.corner_normals, 'vector', nl, np.float32, 3)[lidx]
    if flip and __import__('os').environ.get('LM_PROBE_BACK_FREE', '1') == '1':
        # winding reversed, exact -n as free custom normals: skips normals_split_custom_set (copy_back 14.5 -> 3.8 s
        # on uv25, 3.7 M faces). Votes moved on 0.62 % flipped / 0.52 % sheet area, a probe seed change moves
        # 1.52 % / 2.22 % (2026-12-11).
        dme.flip_normals()
        dme.attributes.new('custom_normal', 'FLOAT_VECTOR', 'CORNER').data.foreach_set('vector', (-cn).ravel())
    elif flip:
        # LM_PROBE_BACK_FREE=0, the old copy: split normals, then flip_normals(). flip_normals() moves the encoded
        # normals with their corners, so the copy shades with the normals a face reversed by
        # orient_parts.reverse_faces gets in the final mesh (5-10 deg off -n on smooth normals).
        dme.normals_split_custom_set(cn)
        dme.flip_normals()
    else:
        dme.attributes.new('custom_normal', 'FLOAT_VECTOR', 'CORNER').data.foreach_set('vector', cn.ravel())
    del cn
    dme.update()
    if read_now:                           # only a copy that read layers through RNA un-shared them
        _release(me)
    return dme


def _back_copy(me, mask, uvname, name):
    return _copy(me, np.flatnonzero(mask), uvname, name, back=True)


def _spatial_groups(me, obj, cap, reach, occ_cap):
    """Heavy scenes: whole furniture pieces in groups of at most cap faces, split by position into about
    ceil(faces / cap) parts of even size (k-d cuts along the longer side), each with the nearby pieces (boxes
    within reach) as shadow casters, nearest first, at most occ_cap faces. A probe bake then holds one group,
    its back copy and its neighbours instead of the whole furniture mesh: 20 M faces in Cycles passed the
    18 GB memory limit (1p-kTB62TB6DyX4-mV4jFA)."""
    nf = len(me.polygons)
    if 'lm_piece' in me.attributes:
        piece = np.empty(nf, np.int32); me.attributes['lm_piece'].data.foreach_get('value', piece)
    else:
        import orient_parts
        piece = orient_parts.parts(me, False).astype(np.int32)
    _, piece = np.unique(piece, return_inverse=True); piece = piece.ravel()
    npc = int(piece.max()) + 1
    cen = np.empty(nf * 3, np.float32); me.polygons.foreach_get('center', cen); cen = cen.reshape(-1, 3)
    m = np.array(obj.matrix_world, np.float64)
    cen = cen @ m[:3, :3].T.astype(np.float32) + m[:3, 3].astype(np.float32)
    lo = np.full((npc, 3), np.inf, np.float32); hi = np.full((npc, 3), -np.inf, np.float32)
    np.minimum.at(lo, piece, cen); np.maximum.at(hi, piece, cen)
    del cen
    faces_of = np.bincount(piece, minlength=npc)
    mid = (lo + hi) / 2

    def split(ids, n=1):
        # n parts, cut at nl / n of the faces (nl = n // 2). Halving until a part fit could double the group
        # count: BDCG dev at an 850 k cap made 30 groups (median 435 k faces) where 17 near-cap parts hold the
        # same faces, and BDCG production probed 32 groups. Every group pays its own copies, shadow casters and
        # Cycles sessions.
        n = max(n, -(-int(faces_of[ids].sum()) // cap))
        if n == 1 or len(ids) == 1:
            return [ids]
        ext = hi[ids].max(0) - lo[ids].min(0)
        ax = int(np.argmax(ext[:2]))                   # floor plan axes only
        o = ids[np.argsort(mid[ids, ax], kind='stable')]
        c = np.cumsum(faces_of[o])
        nl = n // 2
        t = c[-1] * nl / n
        k = int(np.searchsorted(c, t))                 # c[k - 1] < t <= c[k]
        if k < len(o) and c[k] - t <= t - (c[k - 1] if k else 0):
            k += 1                                     # the piece across the cut goes left when that is closer
        k = int(np.clip(k, 1, len(o) - 1))
        return split(o[:k], nl) + split(o[k:], n - nl)

    order = np.argsort(piece, kind='stable')
    bounds = np.r_[0, np.cumsum(faces_of)]
    faces_by = lambda ids: np.sort(np.concatenate([order[bounds[i]:bounds[i + 1]] for i in ids]))
    groups = []
    for ids in split(np.arange(npc)):
        glo, ghi = lo[ids].min(0) - reach, hi[ids].max(0) + reach
        near = np.flatnonzero((lo <= ghi).all(1) & (hi >= glo).all(1))
        near = near[~np.isin(near, ids)]
        gap = np.maximum(np.maximum(lo[near] - hi[ids].max(0), lo[ids].min(0) - hi[near]), 0)
        near = near[np.argsort(np.linalg.norm(gap, axis=1), kind='stable')]
        near = near[np.cumsum(faces_of[near]) <= occ_cap]
        groups.append((faces_by(ids), faces_by(near) if len(near) else np.zeros(0, np.int64)))
    return groups


def atlas_tiles(mesh, uvname):
    """Face centres and corners clearly inside a page. Ignore roundoff across an atlas edge."""
    uv = np.empty(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers[uvname].data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    starts = np.empty(len(mesh.polygons), np.int32)
    counts = np.empty_like(starts)
    mesh.polygons.foreach_get('loop_start', starts)
    mesh.polygons.foreach_get('loop_total', counts)
    found = set()
    outside = 0
    # Work in face ranges: never build per-corner Python integers or a scene-sized floor array.
    for first in range(0, len(starts), 131072):
        face_starts = starts[first:first + 131072]
        count = counts[first:first + 131072]
        corners = uv[face_starts[0]:face_starts[-1] + count[-1]]
        centres = np.add.reduceat(corners, face_starts - face_starts[0], axis=0) / count[:, None]
        for coords, interior_only in ((centres, False), (corners, True)):
            cell = np.floor(coords)
            ok = (cell[:, 0] >= 0) & (cell[:, 0] < 10) & (cell[:, 1] >= 0)
            if interior_only:
                frac = coords - cell
                ok &= ((frac > 1e-3) & (frac < 1 - 1e-3)).all(axis=1)
            else:
                outside += np.count_nonzero(~ok)
            cells = cell[ok]
            found.update(np.unique(1001 + cells[:, 0] + 10 * cells[:, 1]).astype(int).tolist())
    if outside:
        print('UV_OUTSIDE_ATLAS faces', outside, flush=True)
    return sorted(found)



def _probe_image(allt):
    img = bpy.data.images.new('ORIENT_PROBE', PROBE_PX, PROBE_PX, alpha=False, float_buffer=True, tiled=True)
    img.tiles[0].number = allt[0]
    for t in allt[1:]:
        img.tiles.new(tile_number=t)
    for t in img.tiles:
        img.tiles.active = t
        with bpy.context.temp_override(edit_image=img):
            bpy.ops.image.tile_fill(color=(0, 0, 0, 1), width=PROBE_PX, height=PROBE_PX, float=True, alpha=False)
    return img


def _read_tiles(img, allt):
    """Tile pixels through a saved copy (pixels of non-first UDIM tiles are not exposed)."""
    import os, tempfile
    px = {}
    d = tempfile.mkdtemp()
    img.filepath_raw = os.path.join(d, 'probe.<UDIM>.exr'); img.file_format = 'OPEN_EXR'; img.save()
    for t in allt:
        im = bpy.data.images.load(os.path.join(d, f'probe.{t}.exr'))
        a = np.empty(PROBE_PX * PROBE_PX * 4, np.float32); im.pixels.foreach_get(a)
        px[t] = a.reshape(PROBE_PX, PROBE_PX, 4)[..., :3].mean(2)
        bpy.data.images.remove(im); os.remove(os.path.join(d, f'probe.{t}.exr'))
    os.rmdir(d)
    return px


def probe_and_orient(obj, scene, uvname, mats, tiles, ratio=1.5):
    import orient_parts, os
    t0 = time.perf_counter()
    me = obj.data
    nf = len(me.polygons)
    cu, cv = _face_uv(me, uvname)
    tile = 1001 + np.floor(cu).astype(int) + 10 * np.floor(cv).astype(int)
    x = np.clip(((cu % 1) * PROBE_PX).astype(int), 0, PROBE_PX - 1)
    y = np.clip(((cv % 1) * PROBE_PX).astype(int), 0, PROBE_PX - 1)
    del cu, cv
    _release(me)
    # Front side = the bake mesh; back side = a flipped copy (UV moved B_ROWS rows up), both baked in one call
    # (several selected objects, each into its own UV tiles). A scene up to LM_PROBE_BACK_FACES faces (default 2 M)
    # bakes once, as before: the bake mesh itself plus the back copy of every face. A heavier scene bakes in
    # spatial groups (_spatial_groups): a front and a back copy of the group, the pieces within
    # LM_PROBE_REACH_M (1.5 m) as shadow casters, the furniture mesh itself hidden. Each group bakes into a fresh
    # image and is read before the next, so a bake margin never paints over another group's pixels.
    # Group sizes: 2 M + 4 M neighbours held 16.4 GB in one bake and freed only part of it (office, 2026-11-24).
    cap = int(os.environ.get('LM_PROBE_BACK_FACES', 2_000_000))
    group_faces = int(os.environ.get('LM_PROBE_GROUP_FACES', 1_000_000))
    reach = float(os.environ.get('LM_PROBE_REACH_M', 1.5)) * 10          # scene units are 10 cm
    occ_cap = int(os.environ.get('LM_PROBE_OCCLUDER_FACES', 1_500_000))
    split_s = dict.fromkeys(('prep', 'groups', 'copy_front', 'copy_casters', 'copy_back', 'bake', 'read', 'free'), 0.0)
    split_s['prep'] = time.perf_counter() - t0
    tg = time.perf_counter()
    groups = [(None, None)] if nf <= cap else _spatial_groups(me, obj, group_faces, reach, occ_cap)
    _release(me)
    split_s['groups'] = time.perf_counter() - tg
    full_tile_count = 2 * len(tiles)
    probe_tile_count = 0
    keep = {}
    for m in mats:
        keep[m.name] = m.node_tree.nodes['BAKE_TARGET'].image
    me.uv_layers.active = me.uv_layers[uvname]
    spp = scene.cycles.samples
    scene.cycles.samples = PROBE_SPP
    vl = bpy.context.view_layer
    t_bake = 0.0
    clear_keep = scene.render.bake.use_clear
    scene.render.bake.use_clear = False
    # The probe reads one texel per face (its UV centre); the bake margin only fills texels no face covers.
    # ADJACENT_FACES (the lightmap's margin) rasterizes the faces of every tile for that: 21 % of the probe bake
    # time on BDCG dev, while EXTEND gave the same flipped and sheet faces (0 of 2.57 M differ; a seed change
    # moved 34 k flipped faces).
    margin_keep = scene.render.bake.margin_type
    scene.render.bake.margin_type = 'EXTEND'
    hide_keep = obj.hide_render
    fa = np.zeros(nf, np.float32); fb = np.zeros(nf, np.float32)
    sizes = []
    # heavy scenes copy the mesh 3 times per group: read its layers once (source_arrays)
    with source_arrays(me) if len(groups) > 1 else contextlib.nullcontext():
        for gi, (gfaces, occ) in enumerate(groups):
            temp = []
            if gfaces is None:                         # light scene: the bake mesh itself is the front side
                gfaces = np.arange(nf)
                front = obj
            else:
                obj.hide_render = True
                tc = time.perf_counter()
                front = bpy.data.objects.new('ORIENT_PROBE_F', _copy(me, gfaces, uvname, 'ORIENT_PROBE_F', back=False, attrs=True))
                temp.append(front)
                split_s['copy_front'] += time.perf_counter() - tc
                tc = time.perf_counter()
                if len(occ):
                    temp.append(bpy.data.objects.new('ORIENT_PROBE_O', _copy(me, occ, uvname, 'ORIENT_PROBE_O', back=False, attrs=True)))
                split_s['copy_casters'] += time.perf_counter() - tc
            gt = tile[gfaces]
            # Include interior corners as well as centroids so a face that crosses a page keeps both targets.
            group_tiles = tiles if front is obj else atlas_tiles(front.data, uvname)
            allt = list(group_tiles) + [t + 10 * B_ROWS for t in group_tiles]
            probe_tile_count += len(allt)
            img = _probe_image(allt)
            for m in mats:
                m.node_tree.nodes['BAKE_TARGET'].image = img
            tc = time.perf_counter()
            # Heavy scenes: the back copy joins the front copy, so each group is one Cycles session (scene sync,
            # BVH, device upload) instead of two. Same votes (0.0001 % of the area differs); uv25 probe 54 -> 45 s.
            # LM_PROBE_JOIN=0: two objects as before.
            join = front is not obj and os.environ.get('LM_PROBE_JOIN', '1') == '1'
            do = bpy.data.objects.new('ORIENT_PROBE_B', _copy(me, gfaces, uvname, 'ORIENT_PROBE_B', back=True, attrs=join))
            temp.append(do)
            split_s['copy_back'] += time.perf_counter() - tc
            for o in temp:
                o.matrix_world = obj.matrix_world
                scene.collection.objects.link(o)
                o.data.uv_layers.active = o.data.uv_layers[uvname]
            for o in scene.objects:
                o.select_set(False)
            front.select_set(True); do.select_set(True)
            vl.objects.active = front
            if join:
                tj = time.perf_counter()
                dmesh = do.data
                bpy.ops.object.join()
                temp.remove(do)
                bpy.data.meshes.remove(dmesh)
                split_s['join'] = split_s.get('join', 0.0) + time.perf_counter() - tj
            sizes.append((len(gfaces), int(len(occ)) if occ is not None else 0))
            _mem(f'group{gi}_before_bake')
            tb = time.perf_counter()
            bpy.ops.object.bake(type='COMBINED')
            t_bake += time.perf_counter() - tb
            _mem(f'group{gi}_after_bake')
            tr0 = time.perf_counter()
            px = _read_tiles(img, allt)
            for t in np.unique(gt):
                s = gfaces[gt == t]
                fa[s] = px[t][y[s], x[s]]; fb[s] = px[t + 10 * B_ROWS][y[s], x[s]]
            split_s['read'] += time.perf_counter() - tr0
            tf = time.perf_counter()
            for o in temp:
                d = o.data
                bpy.data.objects.remove(o)
                bpy.data.meshes.remove(d)
            bpy.data.images.remove(img)
            obj.hide_render = hide_keep
            _trim()
            split_s['free'] += time.perf_counter() - tf
    split_s['bake'] = t_bake
    print('ORIENT_PROBE_GROUPS', len(groups), 'faces / shadow casters', sizes, flush=True)
    print('ORIENT_PROBE_TILES', probe_tile_count, 'of', len(groups) * full_tile_count, flush=True)
    scene.cycles.samples = spp
    scene.render.bake.use_clear = clear_keep
    scene.render.bake.margin_type = margin_keep
    for m in mats:
        m.node_tree.nodes['BAKE_TARGET'].image = keep[m.name]
    # region vote (area weighted)
    tr = time.perf_counter()
    reg = orient_parts.parts(me, consistent=True)
    _release(me)
    area = np.empty(nf, np.float32); me.polygons.foreach_get('area', area)
    nr = reg.max() + 1
    F = np.bincount(reg, area * fa, nr); Bk = np.bincount(reg, area * fb, nr)
    ref = float(np.median(fa[fa > 0])) if (fa > 0).any() else 1.0
    flip_reg = (Bk > ratio * F) & ((Bk - F) / np.maximum(np.bincount(reg, area, nr), 1e-12) > 0.05 * ref)
    flip = flip_reg[reg]
    # open sheets (curtains, duvet edges, lamp shades): both sides get real light and both
    # are seen. A one-sided bake shows the room side on the window side and the other way
    # round in patches; these regions are baked on both sides (combined_setup) and the post
    # step keeps the lit side per texel.
    A_ = np.maximum(np.bincount(reg, area, nr), 1e-12)
    fm, bm_ = F / A_, Bk / A_
    sheet_reg = (np.minimum(fm, bm_) > 0.25 * np.maximum(fm, bm_)) & (np.maximum(fm, bm_) > 0.05 * ref)
    sheet = sheet_reg[reg]
    t_reg = time.perf_counter() - tr
    orient_parts.apply(obj, flip)
    _release(me)
    info = {'probe_bake_s': round(t_bake, 1), 'regions': int(nr), 'regions_flipped': int(flip_reg.sum()),
            'faces_flipped': int(flip.sum()), 'flipped_area_share': round(float(area[flip].sum() / area.sum()), 4),
            'regions_s': round(t_reg, 1), 'total_s': round(time.perf_counter() - t0, 1),
            'sheet_faces': int(sheet.sum()), 'sheet_area_share': round(float(area[sheet].sum() / area.sum()), 4),
            'split_s': {k: round(v, 1) for k, v in split_s.items()}}
    att = me.attributes.get('lm_sheet') or me.attributes.new('lm_sheet', 'BOOLEAN', 'FACE')
    att.data.foreach_set('value', sheet.tolist())
    return flip, info
