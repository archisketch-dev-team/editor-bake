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


def _face_uv(me, uvname):
    nf = len(me.polygons)
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[uvname].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    ls = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
    return np.add.reduceat(uv[:, 0], ls) / lt, np.add.reduceat(uv[:, 1], ls) / lt


def probe_and_orient(obj, scene, uvname, mats, tiles, ratio=1.5):
    import orient_parts
    t0 = time.perf_counter()
    me = obj.data
    nf = len(me.polygons)
    # temporary probe object = mesh + flipped copy (UV moved B_ROWS rows up)
    pm = me.copy()
    dme = me.copy(); dme.flip_normals(); dme.update()
    co = np.empty(len(dme.vertices) * 3, np.float32); dme.vertices.foreach_get('co', co)
    vn = np.empty(len(dme.vertices) * 3, np.float32); dme.vertices.foreach_get('normal', vn)
    dme.vertices.foreach_set('co', co + vn * FLIP_GAP)
    duv = np.empty(len(dme.loops) * 2, np.float32); dme.uv_layers[uvname].data.foreach_get('uv', duv)
    duv[1::2] += B_ROWS; dme.uv_layers[uvname].data.foreach_set('uv', duv); dme.update()
    po = bpy.data.objects.new('ORIENT_PROBE', pm); do = bpy.data.objects.new('ORIENT_PROBE_B', dme)
    for o in (po, do):
        o.matrix_world = obj.matrix_world
        scene.collection.objects.link(o)
    for o in scene.objects:
        o.select_set(False)
    po.select_set(True); do.select_set(True)
    vl = bpy.context.view_layer
    vl.objects.active = po
    bpy.ops.object.join()
    obj.hide_render = True                       # the probe stands in for the real mesh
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
        n = m.node_tree.nodes['BAKE_TARGET']; keep[m.name] = n.image; n.image = img
    po.data.uv_layers.active = po.data.uv_layers[uvname]
    spp = scene.cycles.samples
    scene.cycles.samples = PROBE_SPP
    tb = time.perf_counter()
    bpy.ops.object.bake(type='COMBINED')
    t_bake = time.perf_counter() - tb
    scene.cycles.samples = spp
    for m in mats:
        m.node_tree.nodes['BAKE_TARGET'].image = keep[m.name]
    obj.hide_render = False
    # per face: front (tile t) / back (tile t + 30) at the UV centroid
    cu, cv = _face_uv(me, uvname)
    tile = 1001 + np.floor(cu).astype(int) + 10 * np.floor(cv).astype(int)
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
    bpy.data.objects.remove(po)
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
