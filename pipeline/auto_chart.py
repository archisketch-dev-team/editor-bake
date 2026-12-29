"""Auto unwrap for lightmap UV2 (one piece, object mode in, object mode out).

Why: Smart UV cuts dense cloth into tens of thousands of shards (bed test, bed_uv_test.py:
Smart UV 66 deg -> 33,475 islands on the master bed, 89 deg still 31,566; the mesh is
already welded, so the shards come from Smart UV itself). Every shard edge is a seam the
lightmap shows as a dark speck.
Here: charts are grown over the mesh surface (region growing on edge-connected faces):
a face joins a chart while its normal stays within CHART_ANGLE of the chart's mean normal
and within CREASE_ANGLE of the neighbour it comes from. Chart borders become seams,
each chart is unwrapped as ONE island (conformal / LSCM), island scales are averaged
(same texel density), then UVPackmaster packs them into 0-1 with a pixel margin.
"""
import math
import os
from collections import deque

import addon_utils
import bmesh
import bpy
import numpy as np

CHART_ANGLE = math.radians(60)
CREASE_ANGLE = math.radians(50)


def grow_charts(bm):
    """Chart number per face, and the count. Plain floats and one neighbour list: numpy calls on 3 numbers at a time
    took 49 s of the LOD server's 300 s on a 3.1M-triangle product; this gives the same charts 4 times sooner."""
    bm.faces.ensure_lookup_table()
    bm.edges.index_update()
    n = len(bm.faces)
    nrm = [tuple(f.normal) for f in bm.faces]
    area = [f.calc_area() for f in bm.faces]
    # The face across each edge, per face in its own edge order; -1 at a border or where more than two faces meet.
    size = [len(f.edges) for f in bm.faces]
    face = np.repeat(np.arange(n), size)
    edge = np.fromiter((e.index for f in bm.faces for e in f.edges), np.int64, len(face))
    uses = np.bincount(edge, minlength=len(bm.edges))
    both = np.bincount(edge, weights=face, minlength=len(bm.edges)).astype(np.int64)
    across = np.where(uses[edge] == 2, both[edge] - face, -1).tolist()
    start = np.concatenate([[0], np.cumsum(size)]).astype(np.int64).tolist()
    chart = [-1] * n
    cos_c, cos_k = math.cos(CHART_ANGLE), math.cos(CREASE_ANGLE)
    c = 0
    for seed in np.argsort(-np.array(area)).tolist():
        if chart[seed] >= 0:
            continue
        chart[seed] = c
        x, y, z = nrm[seed]
        w = area[seed]
        ax, ay, az = x * w, y * w, z * w
        q = deque([seed])
        while q:
            i = q.popleft()
            d = math.sqrt(ax * ax + ay * ay + az * az) + 1e-12
            mx, my, mz = ax / d, ay / d, az / d
            ix, iy, iz = nrm[i]
            for j in across[start[i]:start[i + 1]]:
                if j < 0 or chart[j] >= 0:
                    continue
                x, y, z = nrm[j]
                m = x * mx + y * my + z * mz
                # abs(): winding may be inconsistent (mirrored parts, per-face flips),
                # which split dense cloth into 20k charts with a signed test
                if abs(m) > cos_c and abs(x * ix + y * iy + z * iz) > cos_k:
                    chart[j] = c
                    w = area[j] if m >= 0 else -area[j]
                    ax += x * w
                    ay += y * w
                    az += z * w
                    q.append(j)
        c += 1
    return np.array(chart, np.int64), c


def _inside_unit(obj, uv_name, tol=1e-3):
    """True when every UV of layer uv_name lies in [0, 1] (edit mode: read through bmesh)."""
    bm = bmesh.from_edit_mesh(obj.data)
    layer = bm.loops.layers.uv.get(uv_name)
    if layer is None:
        return True
    uv = np.array([lp[layer].uv[:] for f in bm.faces for lp in f.loops], np.float32)
    return not uv.size or (uv.min() >= -tol and uv.max() <= 1 + tol)


# A pixel margin too wide for the charts leaves no room for the charts themselves. A catalog model of 195,000 triangles
# with split faces has 55,850 charts: on a 1024 px square each has a cell of 4.3 px, half of it a 2 px margin.
# UVPackmaster then searched for over 9 minutes and never answered (prod 2026-12-23: 13 products over the LOD server's
# time limit; a wider margin texture did not make it reliable), and Blender's packer answered in a second with 3% of
# the square filled. So with more charts than fit, the margin is counted on a larger texture (MARGIN_CELL margins to a
# cell) and Blender packs: 3-4 s, 42-45% filled. Up to 4,096 charts at 1024 px and 2 px nothing changes.
# Only for a catalog model (EB_UV_NOMINAL_TEX=1, product_lod_s3.py): its texture size is nominal, no lightmap has one yet.
# A bake passes its real texture size and keeps its margin. (By environment, not by an argument in product_uv2.py: that
# file is part of every stored LOD0's version, and a change there makes the whole catalog's LODs again.)
MARGIN_CELL = 8
HULL_FACES = 1_000_000
NOMINAL_TEX = os.environ.get('EB_UV_NOMINAL_TEX') == '1'


def margin_tex(charts, tex_px, margin_px):
    """The texture size to count the pixel margin on: tex_px, or larger when there are too many charts for it."""
    return max(int(tex_px), math.ceil(MARGIN_CELL * margin_px * math.sqrt(charts)))


def _count_islands(me, uv_name, tex_px, margin_px):
    """Islands of layer uv_name (object mode); just the face count when even that many charts fit."""
    n = len(me.polygons)
    if margin_tex(n, tex_px, margin_px) <= int(tex_px):
        return n
    from bpy_extras.mesh_utils import mesh_linked_uv_islands
    me.uv_layers.active = me.uv_layers[uv_name]
    return len(mesh_linked_uv_islands(me))


def unwrap(obj, uv_name, tex_px, margin_px=2):
    """New UV2 in layer uv_name (must exist and be active). Returns stats dict."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    chart, count = grow_charts(bm)
    for e in bm.edges:
        lf = e.link_faces
        e.seam = bool(len(lf) != 2 or chart[lf[0].index] != chart[lf[1].index])
    bm.to_mesh(me)
    bm.free()
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    me.uv_layers.active = me.uv_layers[uv_name]
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.unwrap(method='CONFORMAL', fill_holes=True, correct_aspect=True, margin=0.0)
    packed = _pack_edit(obj, uv_name, tex_px, margin_px, count)
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.mark_seam(clear=True)
    bpy.ops.object.mode_set(mode='OBJECT')
    return {'charts': int(count), 'packer': packed}


def repack(obj, uv_name, tex_px, margin_px=2):
    """Re-pack the islands already in layer uv_name (e.g. a copy of the render UV) so they fill 0-1.

    The render UV of uploaded models is the modeller's own layout, kept as is by the PBR bake when it is
    valid (render-package-fast modeling/bake/pbr.py), so it often uses only 24-55% of the square. A lightmap
    needs the whole square: same island shapes, scales averaged, UVPackmaster pack with a pixel margin.
    """
    charts = _count_islands(obj.data, uv_name, tex_px, margin_px) if NOMINAL_TEX else 0
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    obj.data.uv_layers.active = obj.data.uv_layers[uv_name]
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    packed = _pack_edit(obj, uv_name, tex_px, margin_px, charts)
    bpy.ops.object.mode_set(mode='OBJECT')
    return {'packer': packed}


def inside_unit_object(obj, uv_name, tol=1e-3):
    """True when every UV of layer uv_name lies in [0, 1] (object mode)."""
    uv = np.empty(len(obj.data.loops) * 2, np.float32)
    obj.data.uv_layers[uv_name].data.foreach_get('uv', uv)
    return not uv.size or (uv.min() >= -tol and uv.max() <= 1 + tol)


def uv_fill(me, uv_name):
    """Share of the 0-1 square covered by the triangles of layer uv_name (overlaps counted twice)."""
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    if not n:
        return 0.0
    t = np.empty(n * 3, np.int64)
    me.loop_triangles.foreach_get('loops', t)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[uv_name].data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)[t].reshape(n, 3, 2)
    return float(0.5 * np.abs((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1])
                              - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])).sum())


def render_uv_check(obj, uv_name):
    """(clean, out_of_range_loops, overlap_faces) of layer uv_name. Object mode in, object mode out.

    clean = every coordinate inside 0-1 and no UV faces overlapping (bpy select_overlap).
    Tiling UVs (SKP-style, coordinates past 1) or stacked/mirrored islands are not clean.
    """
    me = obj.data
    src = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[uv_name].data.foreach_get('uv', src)
    s = src.reshape(-1, 2)
    oob = int(((s < -1e-4) | (s > 1 + 1e-4)).any(1).sum())
    if oob:
        return False, oob, None
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    me.uv_layers.active = me.uv_layers[uv_name]
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.context.scene.tool_settings.use_uv_select_sync = False
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='DESELECT')
    bpy.ops.uv.select_overlap()
    bpy.ops.object.mode_set(mode='OBJECT')
    # Blender 5.x keeps the UV selection in the '.uv_select_face' face attribute.
    att = me.attributes.get('.uv_select_face')
    if att is None:
        overlap = 0
    else:
        sel = np.zeros(len(me.polygons), bool)
        att.data.foreach_get('value', sel)
        overlap = int(sel.sum())
    return overlap == 0, 0, overlap


def _enable_uvpm():
    """Make UVPackmaster usable in this Blender, also after --factory-startup / read_factory_settings.

    Those reset the preferences: the add-on is no longer registered (get_main_props raised KeyError
    'uvpackmaster4') and the engine path is gone, so product_uv2.py always fell back to Blender's pack.
    Same steps as render-package-fast modeling/bake/uvs.py. Engine: UVPACKMASTER_ENGINE_PATH, else
    /opt/uvpackmaster4 (bake image), else the one already in the preferences.
    """
    if 'uvpackmaster4' not in bpy.context.preferences.addons \
            and addon_utils.enable('uvpackmaster4', default_set=True) is None:
        raise RuntimeError('UVPackmaster 4 add-on is unavailable')
    from uvpackmaster4.app_iface import get_prefs
    prefs = get_prefs()
    engine = os.environ.get('UVPACKMASTER_ENGINE_PATH') or ('/opt/uvpackmaster4' if os.path.isdir('/opt/uvpackmaster4') else '')
    if engine and (not prefs.engine_initialized or prefs.engine_path != engine):
        from uvpackmaster4.register_utils import register_engine
        register_engine(engine)
    if not get_prefs().engine_initialized:
        raise RuntimeError('UVPackmaster engine is not registered (set UVPACKMASTER_ENGINE_PATH)')


# ---- GLIM packer (engines/glim/pack: libglim_pack.so, the UV packer of the GLIM lightmapper without its Vulkan part) ----
# LM_UV_PACKER=glim: islands packed by GLIM's bitmap packer (90-degree turns, exhaustive placement) instead of UVPackmaster.
# Measured on 33 dev models (2026-12-08): fill 0.989 x UVPackmaster's (median, mean 0.961, 0.73-1.22), no overlap,
# 0.04-20 s a model. Default uvpm; the library path is EB_GLIM_PACK_LIB (image: /opt/glim/lib/libglim_pack.so).
UV_PACKER = os.environ.get('LM_UV_PACKER', 'uvpm')
GLIM_PACK_LIB = os.environ.get('EB_GLIM_PACK_LIB', '/opt/glim/lib/libglim_pack.so')
_glim = {}


def _glim_lib():
    if 'lib' not in _glim:
        import ctypes
        lib = ctypes.CDLL(GLIM_PACK_LIB)
        u32, f32, b, vp = ctypes.c_uint32, ctypes.c_float, ctypes.c_bool, ctypes.c_void_p
        lib.uvpacker_create.restype = vp
        lib.uvpacker_create.argtypes = [u32, u32, u32, b, b, b, f32]
        lib.uvpacker_set_options.argtypes = [vp, b, u32]
        lib.uvpacker_add_mesh.argtypes = [vp, vp, u32, vp, u32, vp, u32, f32, u32]
        lib.uvpacker_pack.restype = b
        lib.uvpacker_pack.argtypes = [vp]
        lib.uvpacker_get_mesh_uvs.restype = b
        lib.uvpacker_get_mesh_uvs.argtypes = [vp, u32, vp, u32]
        lib.uvpacker_destroy.argtypes = [vp]
        _glim['lib'] = lib
    return _glim['lib']


def _pack_glim(obj, uv_name, tex_px):
    """Pack the islands of layer uv_name into 0-1 with the GLIM packer (object mode in, object mode out).
    The islands keep their (averaged) relative scale; each may turn by 90 degrees. Islands are the triangles joined by
    a shared corner (same position and same UV), as GLIM splits them. The gap is GLIM's own (about 1-2 px at tex_px)."""
    lib = _glim_lib()
    me = obj.data
    me.calc_loop_triangles()
    nt, nl = len(me.loop_triangles), len(me.loops)
    if not nt:
        return
    tri = np.empty(nt * 3, np.uint32); me.loop_triangles.foreach_get('loops', tri)
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
    lv = np.empty(nl, np.int64); me.loops.foreach_get('vertex_index', lv)
    pos = np.ascontiguousarray(co.reshape(-1, 3)[lv])
    uv = np.empty(nl * 2, np.float32); me.uv_layers[uv_name].data.foreach_get('uv', uv)
    uv = np.ascontiguousarray(uv.reshape(-1, 2))
    side = max(64, int(tex_px))
    h = lib.uvpacker_create(side, side, 25, True, True, True, 0.0)
    try:
        lib.uvpacker_set_options(h, True, 0)
        lib.uvpacker_add_mesh(h, pos.ctypes.data, nl, uv.ctypes.data, nl, tri.ctypes.data, len(tri), 1.0, 0)
        if not lib.uvpacker_pack(h):
            raise RuntimeError('GLIM packer found no layout')
        out = np.zeros_like(uv)
        if not lib.uvpacker_get_mesh_uvs(h, 0, out.ctypes.data, nl):
            raise RuntimeError('GLIM packer returned no UVs')
    finally:
        lib.uvpacker_destroy(h)
    used = np.zeros(nl, bool); used[tri] = True
    out[~used] = uv[~used]                     # corners of no triangle (loose edges) keep their UV
    me.uv_layers[uv_name].data.foreach_set('uv', out.ravel())
    me.update()


# LM_UV_PACKER=xatlas: GLIM's packer as above, and a piece whose UV2 fills less than XATLAS_BELOW of the square
# (a few big islands that do not pack tight) gets its charts made again from the geometry by xatlas (pipeline/xatlas_uv.py) when that
# fills at least XATLAS_GAIN times more with an even texel density. Otherwise the layout stays as it is.
# Measured on 14 dev models (2026-12-08): 4 improved (fill 0.23-0.37 -> 0.42-0.71), 10 below the gain and left alone.
XATLAS_BELOW = float(os.environ.get('LM_XATLAS_BELOW', 0.5))
XATLAS_GAIN = float(os.environ.get('LM_XATLAS_GAIN', 1.15))


def xatlas_improve(obj, uv_name, tex_px, fill):
    """Replace layer uv_name by an xatlas layout when it is clearly better (object mode in and out). Returns an info dict ('used' tells)."""
    info = {'used': False, 'fill_before': round(float(fill), 4)}
    if UV_PACKER != 'xatlas' or not (0.0 < fill < XATLAS_BELOW):
        return info
    import xatlas_uv
    me = obj.data
    me.calc_loop_triangles()
    nt, nl = len(me.loop_triangles), len(me.loops)
    if not nt:
        return info
    tri = np.empty(nt * 3, np.int64); me.loop_triangles.foreach_get('loops', tri); tri = tri.reshape(-1, 3)
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
    lv = np.empty(nl, np.int64); me.loops.foreach_get('vertex_index', lv)
    pos = np.ascontiguousarray(co.reshape(-1, 3)[lv])
    old = np.empty(nl * 2, np.float32); me.uv_layers[uv_name].data.foreach_get('uv', old); old = old.reshape(-1, 2)
    a3 = 0.5 * np.linalg.norm(np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]]), axis=1)
    use = tri[a3 > max(1e-12, float(a3.sum()) * 1e-9)]
    if not len(use):
        return info
    try:
        new, st = xatlas_uv.rechart(pos, lv, use, max(64, int(tex_px)))
    except Exception as ex:   # xatlas missing or no layout: keep the layout
        info['error'] = str(ex)[:120]
        return info
    out = old.copy()
    used = np.zeros(nl, bool); used[use.reshape(-1)] = True
    out[used] = new[used]
    new_fill = float(xatlas_uv.tri_area(out, tri).sum())
    p5, p95 = xatlas_uv.density_spread(pos, out, use)
    o5, o95 = xatlas_uv.density_spread(pos, old, use)
    info.update(fill_after=round(new_fill, 4), spread=[round(p5, 3), round(p95, 3)], spread_before=[round(o5, 3), round(o95, 3)], **st)
    if new_fill >= fill * XATLAS_GAIN and new_fill <= 1.0 and st['dropped'] <= max(2, 0.001 * len(use)) \
            and p5 >= min(0.8, o5) and p95 <= max(1.3, o95) and out.min() >= 0.0 and out.max() <= 1.0:
        me.uv_layers[uv_name].data.foreach_set('uv', out.ravel())
        me.update()
        info['used'] = True
    return info


def _blender_pack(tex_px, margin_px, shape='CONCAVE'):
    bpy.ops.uv.pack_islands(rotate=True, scale=True, shape_method=shape,
                            margin_method='FRACTION', margin=margin_px / max(64, tex_px))


def _pack_edit(obj, uv_name, tex_px, margin_px, charts=0):
    """Average island scales and pack all islands of the active layer into 0-1 (edit mode, all selected).
    charts: how many islands there are (margin_tex; 0: not counted)."""
    bpy.context.scene.tool_settings.use_uv_select_sync = False
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.average_islands_scale()
    wide = margin_tex(charts, tex_px, margin_px)
    if NOMINAL_TEX and wide > int(tex_px):
        # Exact outlines fill 1-7% more of the square, but on 3.1M triangles they took over 100 s; hulls took 12 s.
        _blender_pack(wide, margin_px, 'CONVEX' if len(obj.data.polygons) > HULL_FACES else 'CONCAVE')
        return 'blender (many charts)' + (' (fitted)' if _fit_unit(obj, uv_name) else '')
    if UV_PACKER in ('glim', 'xatlas'):
        try:
            bpy.ops.object.mode_set(mode='OBJECT')
            _pack_glim(obj, uv_name, tex_px)
            bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='SELECT')
            packed = 'glim'
            if _fit_unit(obj, uv_name):
                packed += ' (fitted)'
            return packed
        except Exception as ex:   # library missing / no layout: the packers below
            print('AUTO_CHART glim pack failed, uvpm:', ex, flush=True)
            if obj.mode != 'EDIT':
                bpy.ops.object.mode_set(mode='EDIT')
            bpy.ops.mesh.select_all(action='SELECT')
            bpy.ops.uv.select_all(action='SELECT')
    packed = 'uvpm'
    try:
        _enable_uvpm()
        from uvpackmaster4.app_iface import get_main_props
        main = get_main_props(bpy.context)
        main.rotation_enable = True
        main.rotation_step = 90
        main.pixel_margin_enable = True
        main.pixel_margin = margin_px
        main.pixel_margin_tex_size = max(64, int(tex_px))
        r = bpy.ops.uvpackmaster4.pack('EXEC_DEFAULT', mode_id='pack.single_tile', pack_op_type='0')
        if 'FINISHED' not in r:
            raise RuntimeError(r)
    except Exception as ex:   # engine missing / failed: Blender's packer
        print('AUTO_CHART uvpm failed, blender pack:', ex, flush=True)
        _blender_pack(tex_px, margin_px)
        packed = 'blender'
    if packed == 'uvpm' and not _inside_unit(obj, uv_name):
        # UVPackmaster returned FINISHED but left the charts unpacked (sofa ad10cf6c, 1081 charts,
        # 2026-11-26: fill 13.3, UVs up to +-2.8). The caller clamped them into 0-1, which flattened
        # most faces onto the square's border: the lightmap came out as stretched stripes.
        print('AUTO_CHART uvpm left charts outside 0-1, blender pack', flush=True)
        bpy.ops.uv.select_all(action='SELECT')
        _blender_pack(tex_px, margin_px)
        packed = 'blender (uvpm unpacked)'
    if _fit_unit(obj, uv_name):
        packed += ' (fitted)'
    return packed


def _fit_unit(obj, uv_name):
    """Scale and move the whole layout into [0, 1] when it overshoots by a little.

    _inside_unit allows 1e-3, the product LOD check (glb_uv2.mjs) only 1e-4: UVPackmaster layouts that
    touch the border (prod 2026-11-30: a 3-door cabinet and a logo, 1 and 4 primitives) passed here and
    then failed as 'could not create a valid TEXCOORD_1'. One uniform transform keeps the layout."""
    bm = bmesh.from_edit_mesh(obj.data)
    layer = bm.loops.layers.uv.get(uv_name)
    if layer is None:
        return False
    # Read as a stream: with lists of all corners, 5.8M triangles peaked at 12.2 GiB (9.7 now); the LOD server has 12.
    uv = np.fromiter((v for f in bm.faces for lp in f.loops for v in lp[layer].uv), np.float64).reshape(-1, 2)
    if not len(uv):
        return False
    bad = ~np.isfinite(uv)
    if bad.any():           # a degenerate face can come back as NaN; the check counts it as out of range
        uv[bad] = 0.0
    lo, hi = uv.min(axis=0), uv.max(axis=0)
    if not bad.any() and lo.min() >= 0.0 and hi.max() <= 1.0:
        return False
    pad = 1e-5
    scale = (1.0 - 2 * pad) / max(float((hi - lo).max()), 1e-12)
    scale = min(scale, 1.0)
    fitted = (uv - lo) * scale + pad
    for lp, value in zip((lp for f in bm.faces for lp in f.loops), fitted):
        lp[layer].uv = value
    bmesh.update_edit_mesh(obj.data)
    return True
