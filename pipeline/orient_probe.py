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
import time
import bpy
import numpy as np

PROBE_PX = int(__import__('os').environ.get('LM_PROBE_PX', 256))
PROBE_SPP = 4
B_ROWS = 3
FLIP_GAP = 0.002


def _mem(tag):
    try:
        st = dict(l.split(':', 1) for l in open('/proc/self/status') if l.startswith(('VmRSS', 'VmHWM')))
        print('MEM', 'orient_probe', tag, {k: round(int(v.split()[0]) / 1048576, 2) for k, v in st.items()}, flush=True)
    except OSError:
        pass


def _face_uv(me, uvname):
    nf = len(me.polygons)
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[uvname].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    ls = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
    return np.add.reduceat(uv[:, 0], ls) / lt, np.add.reduceat(uv[:, 1], ls) / lt


def _back_copy(me, mask, uvname, name):
    """Flipped copy of the faces in mask, FLIP_GAP behind the surface, its bake UV B_ROWS UDIM
    rows up. Built with foreach_get/set on the selected faces only: a full me.copy() of a
    5 M-face office mesh plus a bmesh delete costs several GB."""
    nf = len(me.polygons)
    ls = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
    sel = np.flatnonzero(mask)
    tots = lt[sel]
    offs = np.cumsum(tots) - tots
    lidx = np.arange(int(tots.sum())) - np.repeat(offs, tots) + np.repeat(ls[sel], tots)
    lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv)
    uverts, inv = np.unique(lv[lidx], return_inverse=True)
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
    vn = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('normal', vn)
    co, vn = co.reshape(-1, 3)[uverts], vn.reshape(-1, 3)[uverts]
    dme = bpy.data.meshes.new(name)
    dme.vertices.add(len(uverts)); dme.vertices.foreach_set('co', (co - vn * FLIP_GAP).ravel())
    dme.loops.add(len(lidx)); dme.loops.foreach_set('vertex_index', inv.astype(np.int32))
    dme.polygons.add(len(sel)); dme.polygons.foreach_set('loop_start', offs.astype(np.int32))
    mi = np.empty(nf, np.int32); me.polygons.foreach_get('material_index', mi)
    dme.polygons.foreach_set('material_index', mi[sel])
    sm = np.empty(nf, bool); me.polygons.foreach_get('use_smooth', sm)
    dme.polygons.foreach_set('use_smooth', sm[sel])
    for m in me.materials:
        dme.materials.append(m)
    for layer in me.uv_layers:
        uv = np.empty(len(me.loops) * 2, np.float32); layer.data.foreach_get('uv', uv)
        uv = uv.reshape(-1, 2)[lidx]
        if layer.name == uvname:
            uv[:, 1] += B_ROWS
        dme.uv_layers.new(name=layer.name).data.foreach_set('uv', uv.ravel())
    dme.update(calc_edges=True)
    # the mesh's own corner normals (custom normals), as the old full me.copy() carried them:
    # without them the copy shades with plain vertex normals and the back side reads other light
    cn = np.empty(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get('vector', cn)
    dme.normals_split_custom_set(cn.reshape(-1, 3)[lidx])
    dme.flip_normals()                     # winding reversed: the copy faces the other way
    dme.update()
    return dme


def probe_and_orient(obj, scene, uvname, mats, tiles, ratio=1.5):
    import orient_parts, os
    t0 = time.perf_counter()
    me = obj.data
    nf = len(me.polygons)
    cu, cv = _face_uv(me, uvname)
    tile = 1001 + np.floor(cu).astype(int) + 10 * np.floor(cv).astype(int)
    # Front side = the bake mesh itself; back side = a flipped copy (UV moved B_ROWS rows up),
    # both baked in one call (several selected objects, each into its own UV tiles). The back
    # copy is made for one group of atlas pages at a time, at most LM_PROBE_BACK_FACES faces
    # (default 2 M): a 691-placement office (5 M faces) held the mesh three times (mesh, front
    # copy, back copy) and passed the 18 GB memory limit. A scene under the limit bakes in one
    # call, with the same geometry as before (front + back of every face).
    cap = int(os.environ.get('LM_PROBE_BACK_FACES', 2_000_000))
    cnt = {t: int((tile == t).sum()) for t in tiles}
    groups, cur, n = [], [], 0
    for t in tiles:
        if cur and n + cnt[t] > cap:
            groups.append(cur); cur, n = [], 0
        cur.append(t); n += cnt[t]
    groups.append(cur)
    img = bpy.data.images.new('ORIENT_PROBE', PROBE_PX, PROBE_PX, alpha=False, float_buffer=True, tiled=True)
    allt = list(tiles) + [t + 10 * B_ROWS for t in tiles]
    img.tiles[0].number = allt[0]
    for t in allt[1:]:
        img.tiles.new(tile_number=t)
    for t in img.tiles:
        img.tiles.active = t
        with bpy.context.temp_override(edit_image=img):
            bpy.ops.image.tile_fill(color=(0, 0, 0, 1), width=PROBE_PX, height=PROBE_PX, float=True, alpha=False)
    keep = {}
    for m in mats:
        nd = m.node_tree.nodes['BAKE_TARGET']; keep[m.name] = nd.image; nd.image = img
    me.uv_layers.active = me.uv_layers[uvname]
    spp = scene.cycles.samples
    scene.cycles.samples = PROBE_SPP
    vl = bpy.context.view_layer
    t_bake = 0.0
    clear_keep = scene.render.bake.use_clear
    scene.render.bake.use_clear = False    # each group bake keeps the back pages of the groups before it
    for gi, grp in enumerate(groups):
        dme = _back_copy(me, np.isin(tile, grp), uvname, 'ORIENT_PROBE_B')
        do = bpy.data.objects.new('ORIENT_PROBE_B', dme)
        do.matrix_world = obj.matrix_world
        scene.collection.objects.link(do)
        dme.uv_layers.active = dme.uv_layers[uvname]
        for o in scene.objects:
            o.select_set(False)
        obj.select_set(True); do.select_set(True)
        vl.objects.active = obj
        _mem(f'group{gi}_before_bake')
        tb = time.perf_counter()
        bpy.ops.object.bake(type='COMBINED')
        t_bake += time.perf_counter() - tb
        _mem(f'group{gi}_after_bake')
        bpy.data.objects.remove(do)
        bpy.data.meshes.remove(dme)
    print('ORIENT_PROBE_GROUPS', [len(g) for g in groups], [sum(cnt[t] for t in g) for g in groups], flush=True)
    scene.cycles.samples = spp
    scene.render.bake.use_clear = clear_keep
    for m in mats:
        m.node_tree.nodes['BAKE_TARGET'].image = keep[m.name]
    # per face: front (tile t) / back (tile t + 30) at the UV centroid
    # read tiles through a saved copy (pixels of non-first UDIM tiles are not exposed)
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
    x = np.clip(((cu % 1) * PROBE_PX).astype(int), 0, PROBE_PX - 1)
    y = np.clip(((cv % 1) * PROBE_PX).astype(int), 0, PROBE_PX - 1)
    fa = np.zeros(nf, np.float32); fb = np.zeros(nf, np.float32)
    for t in tiles:
        s = tile == t
        fa[s] = px[t][y[s], x[s]]; fb[s] = px[t + 10 * B_ROWS][y[s], x[s]]
    bpy.data.images.remove(img)
    # region vote (area weighted)
    tr = time.perf_counter()
    reg = orient_parts.parts(me, consistent=True)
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
    info = {'probe_bake_s': round(t_bake, 1), 'regions': int(nr), 'regions_flipped': int(flip_reg.sum()),
            'faces_flipped': int(flip.sum()), 'flipped_area_share': round(float(area[flip].sum() / area.sum()), 4),
            'regions_s': round(t_reg, 1), 'total_s': round(time.perf_counter() - t0, 1),
            'sheet_faces': int(sheet.sum()), 'sheet_area_share': round(float(area[sheet].sum() / area.sum()), 4)}
    att = me.attributes.get('lm_sheet') or me.attributes.new('lm_sheet', 'BOOLEAN', 'FACE')
    att.data.foreach_set('value', sheet.tolist())
    return flip, info
