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
from collections import deque

import addon_utils
import bmesh
import bpy
import numpy as np

CHART_ANGLE = math.radians(60)
CREASE_ANGLE = math.radians(50)


def grow_charts(bm):
    bm.faces.ensure_lookup_table()
    n = len(bm.faces)
    nrm = np.array([f.normal for f in bm.faces], np.float64)
    area = np.array([f.calc_area() for f in bm.faces])
    chart = -np.ones(n, np.int64)
    cos_c, cos_k = math.cos(CHART_ANGLE), math.cos(CREASE_ANGLE)
    order = np.argsort(-area)
    c = 0
    for seed in order:
        if chart[seed] >= 0:
            continue
        chart[seed] = c
        acc = nrm[seed] * area[seed]
        q = deque([seed])
        while q:
            i = q.popleft()
            f = bm.faces[i]
            mean = acc / (np.linalg.norm(acc) + 1e-12)
            for e in f.edges:
                if len(e.link_faces) != 2:
                    continue
                g = e.link_faces[0] if e.link_faces[1] is f else e.link_faces[1]
                j = g.index
                if chart[j] >= 0:
                    continue
                # abs(): winding may be inconsistent (mirrored parts, per-face flips),
                # which split dense cloth into 20k charts with a signed test
                if abs(nrm[j] @ mean) > cos_c and abs(nrm[j] @ nrm[i]) > cos_k:
                    chart[j] = c
                    acc = acc + nrm[j] * area[j] * (1.0 if nrm[j] @ mean >= 0 else -1.0)
                    q.append(j)
        c += 1
    return chart, c


def _inside_unit(obj, uv_name, tol=1e-3):
    """True when every UV of layer uv_name lies in [0, 1] (edit mode: read through bmesh)."""
    bm = bmesh.from_edit_mesh(obj.data)
    layer = bm.loops.layers.uv.get(uv_name)
    if layer is None:
        return True
    uv = np.array([lp[layer].uv[:] for f in bm.faces for lp in f.loops], np.float32)
    return not uv.size or (uv.min() >= -tol and uv.max() <= 1 + tol)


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
    bpy.context.scene.tool_settings.use_uv_select_sync = False
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.average_islands_scale()
    packed = 'uvpm'
    try:
        addon_utils.enable('uvpackmaster4', default_set=False)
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
        bpy.ops.uv.pack_islands(rotate=True, scale=True, shape_method='CONCAVE',
                                margin_method='FRACTION', margin=margin_px / max(64, tex_px))
        packed = 'blender'
    if packed == 'uvpm' and not _inside_unit(obj, uv_name):
        # UVPackmaster returned FINISHED but left the charts unpacked (sofa ad10cf6c, 1081 charts,
        # 2026-11-26: fill 13.3, UVs up to +-2.8). The caller clamped them into 0-1, which flattened
        # most faces onto the square's border: the lightmap came out as stretched stripes.
        print('AUTO_CHART uvpm left charts outside 0-1, blender pack', flush=True)
        bpy.ops.uv.select_all(action='SELECT')
        bpy.ops.uv.pack_islands(rotate=True, scale=True, shape_method='CONCAVE',
                                margin_method='FRACTION', margin=margin_px / max(64, tex_px))
        packed = 'blender (uvpm unpacked)'
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.mark_seam(clear=True)
    bpy.ops.object.mode_set(mode='OBJECT')
    return {'charts': int(count), 'packer': packed}
