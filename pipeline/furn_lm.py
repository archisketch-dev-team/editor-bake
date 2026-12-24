"""Furniture lightmap on top of the space lightmap (local test on test.blend).

unwrap: every furniture piece -> its own low copy:
          * meshes under 'items' and every collection instance (duplicated placements)
            are realised as separate items in world space;
          * zfighting Solidify and rug fur (RE_SurfaceFur) off -> plain mesh;
          * mirrored transforms flip the winding back; merge 0.01 mm; low decimate rule.
        Faces are split by material into
          * Furniture_Lightmap : ordinary surfaces, light + shadow lightmap, 1K tiles
          * Furniture_Special  : alpha (opacity < 1) or reflective (metal >= .9 or
                                 roughness <= .05) surfaces, all sharing ONE material
                                 on 512 tiles (RGBA albedo + roughness/metal sheet).
        Each item keeps its own unwrap as one block; blocks are shelf-packed by size.
bake  : SimpleBake CyclesBake per object: light (diffuse direct+indirect), shadow (AO 1 m),
        albedo, emission; special adds alpha and roughness/metal. light/shadow are
        baked a second time with flipped normals (two-sided, max taken in post) so a
        face whose winding points into the floor or a wall still gets its open side.
Run: blender -b --python furn_lm.py -- <stage> <space_work_dir> <work_dir> <out_dir> <simplebake_parent> <bake_module_dir>
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import addon_utils
import bmesh
import bpy
import numpy as np
from mathutils import Matrix

stage, space_work, work, out, sb_parent, bake_dir = sys.argv[sys.argv.index('--') + 1:]
WORK, OUT = Path(work), Path(out)
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
TILE = int(os.environ.get('LM_TILE', 1024))
SPECIAL_TILE = 512
SAMPLES = int(os.environ.get('LM_SAMPLES', 12))  # sweep 12/16/24/32/128: cleaned sheet noise within ~5 %
# Cycles honours time_limit while baking; caps sampling only (sync / save / denoise extra).
TIME_LIMIT = float(os.environ.get('LM_TIME_LIMIT', 10))
PX_PER_CM = float(os.environ.get('LM_PX_PER_CM', 0.5))
SPECIAL_PX_PER_CM = 0.25
UNIT_CM = 10.0
UV = 'SimpleBake'
# FURN_MODE=high: original meshes (no decimate, no material split), own UV2 lightmap,
# plus the engine's effective opacity. FURN_MODE=low (default): gltf_low path below.
HIGH = os.environ.get('FURN_MODE', 'low') == 'high'
SUFFIX = '_high' if HIGH else ''
OBJECTS = ({'Furniture_High': ('furnhi', TILE)} if HIGH else
           {'Furniture_Lightmap': ('furn', TILE), 'Furniture_Special': ('furnsp', SPECIAL_TILE)})
t0 = time.perf_counter()
report_path = OUT / f'report_furn_{stage}{SUFFIX}.json'
report = {'stage': stage, 'timings': {}}


def tick(name, **extra):
    report['timings'][name] = round(time.perf_counter() - t0, 1)
    report.update(extra)
    report_path.write_text(json.dumps(report, indent=1, default=str))
    print('FURN_LM', name, report['timings'][name], flush=True)


# ---------------------------------------------------------------- materials
def _surface_shader(mat):
    if mat is None or not mat.use_nodes:
        return None
    outs = [n for n in mat.node_tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output]
    if not outs or not outs[0].inputs['Surface'].is_linked:
        return None
    return outs[0], outs[0].inputs['Surface'].links[0].from_node


def pbr_sockets(mat):
    """(alpha socket, roughness source, metal source) as (socket, channel) pairs."""
    found = _surface_shader(mat)
    if not found:
        return None
    shader = found[1]
    if shader.type == 'GROUP' and shader.node_tree and shader.node_tree.name.split('.')[0] == 'GLTF_NODE':
        # GLTF_NODE: ROME -> Separate RGB, G = roughness, B = metallic; AP = opacity.
        return (shader.inputs['AP'], 0), (shader.inputs['ROME'], 1), (shader.inputs['ROME'], 2), shader
    if shader.type == 'BSDF_PRINCIPLED':
        return (shader.inputs['Alpha'], 0), (shader.inputs['Roughness'], 0), (shader.inputs['Metallic'], 0), shader
    return None


def channel_range(socket, channel):
    """(min, max) of what feeds socket[channel]; None when it cannot be read."""
    if not socket.is_linked:
        v = socket.default_value
        v = float(v[channel] if hasattr(v, '__len__') else v)
        return v, v
    link = socket.links[0]
    node, name = link.from_node, link.from_socket.name
    if node.type in ('SEPARATE_COLOR', 'SEPRGB', 'SEPARATE_RGB'):
        channel = {'Red': 0, 'R': 0, 'Green': 1, 'G': 1, 'Blue': 2, 'B': 2}.get(name, 0)
        if not node.inputs[0].is_linked:
            return None
        link = node.inputs[0].links[0]
        node, name = link.from_node, link.from_socket.name
    if node.type == 'TEX_IMAGE' and node.image is not None and node.image.size[0]:
        img = node.image.copy()
        if max(img.size) > 128:
            img.scale(128, 128)
        px = np.empty(len(img.pixels), dtype=np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        px = px.reshape(-1, 4)[:, 3 if name == 'Alpha' else channel]
        # 5th / 95th percentile: a few stray texels must not turn a whole
        # opaque material (door, piano) into an alpha or metal one.
        return float(np.percentile(px, 5)), float(np.percentile(px, 95))
    return None


def special_reason(mat, cache={}):
    if mat is None:
        return None
    if mat.name in cache:
        return cache[mat.name]
    reason = None
    s = pbr_sockets(mat)
    if s:
        alpha = channel_range(*s[0])
        rough = channel_range(*s[1])
        metal = channel_range(*s[2])
        if alpha is not None and alpha[0] < .98:
            reason = 'alpha'
        elif (metal is not None and metal[1] >= .9) or (rough is not None and rough[0] <= .05):
            reason = 'reflective'
    cache[mat.name] = reason
    return reason


# ---------------------------------------------------------------- unwrap
def sources(scene):
    """(name, evaluated-able object, world matrix) for every furniture piece."""
    found = []

    def walk(o):
        if o.type == 'MESH' and not o.hide_render:
            found.append((o.name, o, o.matrix_world.copy()))
        for c in o.children:
            walk(c)
    for c in bpy.data.objects['items'].children:
        walk(c)
    instancers = [o for o in scene.objects
                  if o.instance_type == 'COLLECTION' and o.instance_collection and not o.hide_render]
    for inst in instancers:
        col = inst.instance_collection
        base = inst.matrix_world @ Matrix.Translation(-col.instance_offset)
        for o in col.all_objects:
            if o.type == 'MESH':
                found.append((inst.name + ':' + o.name, o, base @ o.matrix_world))
    return found, instancers


def block_pack(blocks, tile, density):
    """Shelf-pack square blocks (largest first) into tile x tile UDIM tiles."""
    GAP, MAX_TILES = 8, int(os.environ.get('LM_MAX_TILES', 30))   # was 20; MIN_TEXELS_PER_FACE 3 needs room
    while True:
        sides = [max(16, min(tile - 2 * GAP, int(math.sqrt(a / .6) * density))) for a in blocks]
        order = sorted(range(len(blocks)), key=lambda i: -sides[i])
        shelves, place = [], {}   # shelves: [tile, y, height, x]
        for i in order:
            s = sides[i]
            spot = next((sh for sh in shelves if sh[2] >= s and sh[3] + s + GAP <= tile), None)
            if spot is None:
                tops = {}
                for sh in shelves:
                    tops[sh[0]] = max(tops.get(sh[0], GAP), sh[1] + sh[2] + GAP)
                t = next((t for t in sorted(tops) if tops[t] + s + GAP <= tile), None)
                if t is None:
                    t = len(tops)
                    tops[t] = GAP
                spot = [t, tops[t], s, GAP]
                shelves.append(spot)
            place[i] = (spot[0], spot[3], spot[1], s)
            spot[3] += s + GAP
        n = 1 + max(p[0] for p in place.values())
        if n <= MAX_TILES:
            return place, n, density
        density *= .85


# Scene face budget (high mode). Offices repeat the same chair / desk hundreds of times: a prod office
# (1p-kTB62TB6DyX4-mV4jFA, 691 placements, 79k-face chairs) needed > 18 GB just to join the pieces and
# would have shipped a ~800 MB GLB. Above the budget, products placed more than once are simplified
# first (one ratio for all of them, every placement alike), single pieces only if that is not enough.
# OFF by default (0) since 2026-11-23: one ratio for a whole product broke every piece of the office
# (chairs at 2 % lost their bases and floated, seats became shards up to 60 mm off). Faces are now cut
# per mesh, shape-bounded, by the LOD0 step (run_pipeline.sh EB_LOD0_ERROR) before anything else.
FACE_BUDGET = int(os.environ.get('LM_FACE_BUDGET', 0))
MIN_REPEAT_RATIO = float(os.environ.get('LM_MIN_REPEAT_RATIO', 0.04))
MIN_SINGLE_RATIO = float(os.environ.get('LM_MIN_SINGLE_RATIO', 0.3))
MIN_KEEP_FACES = int(os.environ.get('LM_MIN_KEEP_FACES', 1500))   # a mesh never goes below this (small parts stay)


def face_plan(srcs):
    """Decimate ratio per source piece name so the scene fits FACE_BUDGET, and a summary."""
    placements = {}                      # product -> {placement: faces}
    piece_of = {}
    for name, src, _ in srcs:
        if ':' in name:                  # collection instance: '<instancer>:<object>'
            inst = bpy.data.objects.get(name.split(':', 1)[0])
            place = inst.name if inst else name
            pid = str(inst.get('id', '')) if inst else ''
        else:                            # the first placement under 'items'
            top = src
            while top.parent and top.parent.name != 'items':
                top = top.parent
            place, pid = top.name, str(top.get('id', ''))
        pid = pid or place
        faces = len(src.data.polygons) if src.type == 'MESH' else 0
        placements.setdefault(pid, {}).setdefault(place, 0)
        placements[pid][place] += faces
        piece_of[name] = (pid, faces)
    total = sum(f for p in placements.values() for f in p.values())
    rep_f = sum(f for p in placements.values() if len(p) > 1 for f in p.values())
    single_f = total - rep_f
    r_rep = r_single = 1.0
    if HIGH and FACE_BUDGET > 0 and total > FACE_BUDGET:
        if rep_f:
            r_rep = min(1.0, max(MIN_REPEAT_RATIO, (FACE_BUDGET - single_f) / rep_f))
        if single_f + r_rep * rep_f > FACE_BUDGET and single_f:
            r_single = min(1.0, max(MIN_SINGLE_RATIO, (FACE_BUDGET - r_rep * rep_f) / single_f))
    ratios = {}
    for name, (pid, faces) in piece_of.items():
        r = r_rep if len(placements[pid]) > 1 else r_single
        if r < 1 and faces > MIN_KEEP_FACES:
            ratios[name] = max(r, MIN_KEEP_FACES / faces)
    summary = {'faces': total, 'budget': FACE_BUDGET, 'repeated_faces': rep_f, 'ratio_repeated': round(r_rep, 3),
               'ratio_single': round(r_single, 3), 'products': len(placements),
               'repeated_products': sum(1 for p in placements.values() if len(p) > 1)}
    return ratios, summary


def decimate(o, ratio):
    """Collapse-decimate the object's mesh in place (UVs and attributes are interpolated)."""
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    dec = o.modifiers.new('budget', 'DECIMATE')
    dec.decimate_type = 'COLLAPSE'
    dec.ratio = ratio
    bpy.ops.object.modifier_apply(modifier=dec.name)


MIN_UV2_FILL = float(os.environ.get('LM_MIN_UV2_FILL', 0.1))
MAX_UV2_DEGENERATE = 0.05


def uv2_usable(me, name):
    """(ok, fill, degenerate share). A UV2 that is 'clean' (inside 0-1, no overlap) can still
    be useless: the pendant / plant / hat render UVs used 0.3% of the square with 92-99%
    of the faces collapsed to ~0 area, so their lightmap had 82-235 texels and baked black."""
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    if not n:
        return False, 0.0, 1.0
    t = np.empty(n * 3, np.int64)
    me.loop_triangles.foreach_get('loops', t)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[name].data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)[t].reshape(n, 3, 2)
    a = 0.5 * np.abs((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1])
                     - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1]))
    fill = float(a.sum())
    degenerate = float((a < 1e-9).mean())
    return fill >= MIN_UV2_FILL and degenerate <= MAX_UV2_DEGENERATE, fill, degenerate


def _uv_fill(me, name):
    me.calc_loop_triangles()
    n = len(me.loop_triangles)
    if not n:
        return 0.0
    t = np.empty(n * 3, np.int64)
    me.loop_triangles.foreach_get('loops', t)
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[name].data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)[t].reshape(n, 3, 2)
    return float(0.5 * np.abs((uv[:, 1, 0] - uv[:, 0, 0]) * (uv[:, 2, 1] - uv[:, 0, 1])
                              - (uv[:, 2, 0] - uv[:, 0, 0]) * (uv[:, 1, 1] - uv[:, 0, 1])).sum())


PACK_SHAPE = os.environ.get('LM_PACK_SHAPE', 'AABB')


def _pack_active():
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.average_islands_scale()
    # shape_method default (CONCAVE) took 30-80 s on a 2k-face piece; AABB is ~instant.
    bpy.ops.uv.pack_islands(udim_source='CLOSEST_UDIM', rotate=True, scale=True, shape_method=PACK_SHAPE,
                            margin_method='FRACTION', margin=0.002)


MIN_ISLAND_PX = float(os.environ.get('LM_MIN_ISLAND_PX', 2.5))   # island side, texels
GAP_PX = float(os.environ.get('LM_GAP_PX', 4.0))                   # gap between islands, texels (was 3)


def _grow_small_islands(piece):
    """Bed fix: Smart UV on dense cloth gave thousands of islands under 1 texel (80% of the
    islands on the bed) with ~1 px gaps, so those faces read a neighbour's (often dark)
    texel. Islands smaller than MIN_ISLAND_PX on the expected block are scaled up around
    their centre, then everything is re-packed with a GAP_PX margin on that block."""
    from bpy_extras import mesh_utils
    me = piece.data
    uvl = me.uv_layers[UV]
    uv = np.empty(len(me.loops) * 2, np.float32)
    uvl.data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    fill = _uv_fill(me, UV)
    area_cm2 = sum(p.area for p in me.polygons) * UNIT_CM * UNIT_CM
    # same block side as block_pack, including the per-face texel floor (dense cloth)
    need = len(me.polygons) * MIN_TEXELS_PER_FACE / (PX_PER_CM ** 2)
    side = min(TILE - 16, math.sqrt(max(area_cm2 / max(fill, .02), need)) * PX_PER_CM)
    min_side = MIN_ISLAND_PX / side
    starts = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get('loop_start', starts)
    totals = np.empty(len(me.polygons), np.int64); me.polygons.foreach_get('loop_total', totals)
    grown = 0
    for isl in mesh_utils.mesh_linked_uv_islands(me):
        loops = np.concatenate([np.arange(starts[f], starts[f] + totals[f]) for f in isl])
        pts = uv[loops]
        lo, hi = pts.min(0), pts.max(0)
        ext = max(float((hi - lo).max()), 1e-9)
        if ext < min_side:
            c = (lo + hi) / 2
            uv[loops] = c + (pts - c) * (min_side / ext)
            grown += 1
    uvl.data.foreach_set('uv', uv.ravel())
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(udim_source='CLOSEST_UDIM', rotate=True, scale=True, shape_method=PACK_SHAPE,
                            margin_method='FRACTION', margin=min(0.05, GAP_PX / side))
    bpy.ops.object.mode_set(mode='OBJECT')
    return grown


def render_uv_check(piece, render_name):
    """(clean, out_of_range_loops, overlap_faces) of the piece's own render UV (auto_chart.render_uv_check)."""
    return auto_chart.render_uv_check(piece, render_name)


# Bed check (bed_probe3.py, top-view ray grid on 3 beds): the black specks seen from above
# were faces of 0.3-1 texel (duvet / pillow, p50 0.17-0.67 texel per visible face) whose
# texel the bake never wrote (front 0.001, back 0). 3 texels per face gives every face a
# texel centre of its own in most cases; furn_web fills the rest from written neighbours.
MIN_TEXELS_PER_FACE = float(os.environ.get('LM_MIN_TEXELS_PER_FACE', 3.0))
# Legacy per-piece UV2 .npy cache, only for runs WITHOUT the model cache (LM_MODEL_CACHE=0).
# It used to be keyed by the mesh datablock name (+ loop count check): two different models
# with the same name and loop count could get each other's UV2, and a "cold" mc3 run took 134
# of 136 UV2s from it. Now: off unless LM_UV2_CACHE is set, keyed by a geometry + UV1 hash,
# and never used next to the model cache (mc4 holds UV2 itself).
UV2_CACHE = Path(os.environ['LM_UV2_CACHE']) if os.environ.get('LM_UV2_CACHE') else None
HERE = os.path.dirname(os.path.abspath(__file__))
UV2_KEY_VER = 'uv2k2'


def _uv2_key(me):
    """Content key of a piece mesh: vertex positions, topology and every UV layer except the
    lightmap layer being made (so UV1 is part of it)."""
    import hashlib
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
    lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv)
    lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', lt)
    h = hashlib.sha1(np.round(co, 5).tobytes() + lv.tobytes() + lt.tobytes())
    for layer in me.uv_layers:
        if layer.name == UV:
            continue
        uv = np.empty(len(me.loops) * 2, np.float32); layer.data.foreach_get('uv', uv)
        h.update(layer.name.encode() + np.round(uv, 6).tobytes())
    h.update(f'{UV2_KEY_VER}|{AUTO_CHART}'.encode())
    return h.hexdigest()


AUTO_CHART = os.environ.get('LM_AUTO_CHART', '1') == '1'
sys.path.insert(0, HERE)
import auto_chart  # noqa: E402


def stored_uv2(src, piece, use_npy=True):
    """UV2 made earlier for this model in the content-keyed .npy cache (use_npy, legacy runs only).
    The model's own channel 2 is read by lightmap_uv (uv_channels)."""
    me = piece.data
    n = len(me.loops) * 2
    if not use_npy or UV2_CACHE is None:
        return None
    p = UV2_CACHE / f'{_uv2_key(me)}.npy'
    if p.exists():
        buf = np.load(p)
        if buf.size == n:
            return buf
    return None


def save_uv2(src, piece):
    """Same key as the lookup: the lightmap layer itself is not part of it."""
    if UV2_CACHE is None:
        return
    UV2_CACHE.mkdir(parents=True, exist_ok=True)
    buf = np.empty(len(piece.data.loops) * 2, np.float32)
    piece.data.uv_layers[UV].data.foreach_get('uv', buf)
    np.save(UV2_CACHE / f'{_uv2_key(piece.data)}.npy', buf)


# ---- per-model bake prep cache -------------------------------------------------
# The coplanar / duplicate clean-up on the joined furniture mesh took 260-380 s of the
# 400-520 s unwrap, every bake, though it only depends on the model. Each model is now
# cleaned on its own (welded, duplicate + coplanar faces removed, UV2 made) and the
# result is stored as a mesh datablock (local space, original winding, UV2 'SimpleBake'
# in 0-1, no materials) keyed by a hash of the model geometry. Any later scene that
# places the same model loads it and skips weld, clean-up and unwrap; only the pack
# into the scene's atlas is per scene. On the farm this maps onto the prepared-product
# cache of the CPU furniture-snapshot job (render-cache/prepared-products, S3).
MODEL_CACHE = os.environ.get('LM_MODEL_CACHE', '1') == '1'
MODEL_CACHE_DIR = Path(os.environ['LM_MODEL_CACHE_DIR']) if os.environ.get('LM_MODEL_CACHE_DIR') else None
if MODEL_CACHE and MODEL_CACHE_DIR is None:
    raise SystemExit('FURN_LM error: LM_MODEL_CACHE=1 needs LM_MODEL_CACHE_DIR')
# mc4: UV2 no longer taken from the name-keyed .npy cache on a model-cache miss (mc3 entries
# could hold such a UV2), so every mc3 entry is a miss.
# mc8: corner normals kept through the weld (mc7 entries hold the turned normals)
# mc9: corner normals kept through the scale-space transform (non-uniform scale)
MODEL_CACHE_VER = 'mc9'   # bump when the clean-up or unwrap rules change (mc6: hidden faces unwrapped too, mc7: own UV re-packed)
# UV2 checks at the model stage (moved from lm_repack.py): a reused UV that squeezes part of
# the surface far below the model's own texel density (wardrobe doors: 1.2 m2 triangles on a
# few texels) is re-unwrapped once here; the scene atlas never edits UV2 again.
STRETCH_RATIO = float(os.environ.get('LM_STRETCH_RATIO', 0.2))   # "squeezed" = below this x median density
STRETCH_MAX = float(os.environ.get('LM_STRETCH_MAX', 0.15))      # re-unwrap above this surface share
MODEL_UV = 'UV2_Model'    # per-model UV2 kept on the scene mesh; 'SimpleBake' becomes the atlas UV
# Non-uniform placements (a 500 mm box stretched to a 27 m x 0.25 m beam, a 1 m ceiling tile to 2.7 x 7.9 m)
# keep the model's own / stored UV2 drawn for the unstretched model: one axis got 3-100x fewer texels than
# the other, and the lightmap came out as smeared stripes (BDCGhiICQueJKZLCps-aew, 2026-12-03). The area
# checks above cannot see it (each face keeps its share of the square). For such placements the UV2 is
# checked for anisotropy in scale space and re-unwrapped when too much of the surface is stretched.
ANISO_SCALE = float(os.environ.get('LM_ANISO_SCALE', 1.25))   # placement scale max/min that triggers the check
ANISO_RATIO = float(os.environ.get('LM_ANISO_RATIO', 2.5))    # "stretched" = texel aspect above this
ANISO_MAX = float(os.environ.get('LM_ANISO_MAX', 0.2))        # re-unwrap above this surface share


def non_uniform(mw):
    sc = [abs(v) for v in mw.to_scale()]
    return max(sc) / max(min(sc), 1e-9) > ANISO_SCALE


def uv_aniso_share(me, name):
    """Surface share whose UV -> surface mapping stretches one direction more than ANISO_RATIO x the other."""
    me.calc_loop_triangles(); nt = len(me.loop_triangles)
    if not nt:
        return 0.0
    tl = np.empty(nt * 3, np.int64); me.loop_triangles.foreach_get('loops', tl)
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', lv)
    co = np.empty(len(me.vertices) * 3, np.float64); me.vertices.foreach_get('co', co)
    uv = np.empty(len(me.loops) * 2, np.float64); me.uv_layers[name].data.foreach_get('uv', uv)
    p = co.reshape(-1, 3)[lv[tl]].reshape(nt, 3, 3)
    t = uv.reshape(-1, 2)[tl].reshape(nt, 3, 2)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    ok = (np.abs(det) > 1e-12) & (area > 0)
    if not ok.any():
        return 0.0
    det = np.where(ok, det, 1.0)[:, None]
    ju = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det          # d(surface)/du
    jv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det          # d(surface)/dv
    a, b, c = (ju * ju).sum(1), (ju * jv).sum(1), (jv * jv).sum(1)
    h = np.sqrt(np.maximum(((a - c) * 0.5) ** 2 + b * b, 0))
    l1, l2 = (a + c) * 0.5 + h, np.maximum((a + c) * 0.5 - h, 1e-30)
    aniso = np.sqrt(l1 / l2)
    w = np.where(ok, area, 0.0)
    return float(w[aniso > ANISO_RATIO].sum() / max(float(w.sum()), 1e-30))


# LM_MODEL_CACHE_ANY_PACKER=0: a model cached under another UV2 packer is prepared again (before 2026-12-10)
ANY_PACKER_CACHE = os.environ.get('LM_MODEL_CACHE_ANY_PACKER', '1') == '1'


def model_cache_key(me, mw, packer=True):
    """Geometry + UV1 key of a model (not of its placement): vertex positions, topology,
    every UV layer, shading normals, material slots per face, and the scale (the clean-up
    tolerances are in scene units). Location / rotation are not part of it."""
    import hashlib
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
    lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv)
    lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', lt)
    mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi)
    h = hashlib.sha1(np.round(co, 5).tobytes() + lv.tobytes() + lt.tobytes() + mi.tobytes())
    for layer in me.uv_layers:
        uv = np.empty(len(me.loops) * 2, np.float32); layer.data.foreach_get('uv', uv)
        h.update(layer.name.encode() + np.round(uv, 6).tobytes())
    cn = np.empty(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get('vector', cn)
    h.update(np.round(cn, 3).tobytes())
    sc = mw.to_scale()
    h.update(('%s|%.4f|%.4f|%.4f|%s|%s|%g|%g|%g' % (MODEL_CACHE_VER, abs(sc.x), abs(sc.y), abs(sc.z), AUTO_CHART,
                                                    TILE, MIN_TEXELS_PER_FACE, STRETCH_RATIO, STRETCH_MAX)).encode())
    if non_uniform(mw):
        h.update(('|aniso1|%g|%g|%g' % (ANISO_SCALE, ANISO_RATIO, ANISO_MAX)).encode())
    base = h.copy()
    if packer and auto_chart.UV_PACKER != 'uvpm':   # another UV2 packer is another cache entry (UVPackmaster keys stay as they were)
        h.update(f'|packer:{auto_chart.UV_PACKER}'.encode())
        if auto_chart.UV_PACKER == 'xatlas':    # the xatlas thresholds change which pieces are re-charted
            h.update(f'|xatlas:{auto_chart.XATLAS_BELOW:g}|{auto_chart.XATLAS_GAIN:g}'.encode())
    return (h.hexdigest(), base.hexdigest()) if packer == 'both' else h.hexdigest()


def uv_stretch_share(me, name):
    """Surface share whose UV density is under STRETCH_RATIO x the model's area-weighted median."""
    nf = len(me.polygons)
    if not nf:
        return 0.0
    me.calc_loop_triangles(); nt = len(me.loop_triangles)
    tl = np.empty(nt * 3, np.int64); me.loop_triangles.foreach_get('loops', tl)
    tp = np.empty(nt, np.int64); me.loop_triangles.foreach_get('polygon_index', tp)
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[name].data.foreach_get('uv', uv)
    t = uv.reshape(-1, 2)[tl].reshape(nt, 3, 2)
    ta = 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
    fuv = np.bincount(tp, ta, nf)
    w = np.empty(nf, np.float32); me.polygons.foreach_get('area', w)
    d = fuv / np.maximum(w, 1e-12)
    o = np.argsort(d); c = np.cumsum(w[o]) / max(float(w.sum()), 1e-12)
    med = d[o][min(np.searchsorted(c, 0.5), nf - 1)]
    return float(w[d < STRETCH_RATIO * med].sum() / max(float(w.sum()), 1e-12))


def prepare_model(o, src, key, aniso=False):
    """Weld, UV2 (copy of a clean channel 2, else of a clean UV1, else re-unwrap; also when stretched), clean-up.
    o.data is in scale space (local x |scale|). Saved to the cache, and the in-memory mesh is
    replaced by the saved one so the first placement is bit-identical to every later one."""
    bpy.ops.object.select_all(action='DESELECT')
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    import hashlib
    ru = next((l for l in o.data.uv_layers if l.active_render), o.data.uv_layers[0] if o.data.uv_layers else None)
    uv1_sha = None
    if ru is not None:
        b = np.empty(len(o.data.loops) * 2, np.float32); ru.data.foreach_get('uv', b)
        uv1_sha = hashlib.sha1(np.round(b, 6).tobytes()).hexdigest()
    t0 = time.perf_counter()
    # Faces hidden in edit mode still render, but every edit-mode step below (weld, unwrap, pack)
    # skips them: sofa ad10cf6c had 69,927 of 99,565 faces hidden, they kept the render UV copy
    # (+-2.8), the 0-1 clamp flattened them and the lightmap came out as stretched stripes.
    reveal(o.data)
    keep_corner_normals(o.data)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=1e-4)
    bpy.ops.object.mode_set(mode='OBJECT')
    t_weld = time.perf_counter()
    fill, how, check = lightmap_uv(o)   # the model cache is the only UV2 cache here
    t_uv = time.perf_counter()
    st = uv_stretch_share(o.data, UV)
    check['stretch'] = round(st, 3)
    if st > STRETCH_MAX and how != 'reunwrap':
        o.data.uv_layers.remove(o.data.uv_layers[UV])
        fill, how, check2 = lightmap_uv(o, None, force=True)
        check.update(check2)
        check['stretch_after'] = round(uv_stretch_share(o.data, UV), 3)
        how = 'reunwrap_stretch'
    if aniso and not how.startswith('reunwrap'):
        an = uv_aniso_share(o.data, UV)
        check['aniso'] = round(an, 3)
        if an > ANISO_MAX:
            o.data.uv_layers.remove(o.data.uv_layers[UV])
            fill, how, check2 = lightmap_uv(o, None, force=True)
            check.update(check2)
            check['aniso_after'] = round(uv_aniso_share(o.data, UV), 3)
            how = 'reunwrap_aniso'
    t_re = time.perf_counter()
    check['uv2_method'] = {'own': 'COPY', 'channel2': 'CHANNEL2', 'stored': 'STORED'}.get(how, 'REUNWRAP')
    check['cleaned_faces'] = remove_duplicate_faces(o)
    restore_corner_normals(o.data)
    t_clean = time.perf_counter()
    check['sec'] = {'weld': round(t_weld - t0, 2), 'uv_check_copy_unwrap': round(t_uv - t_weld, 2),
                    'stretch_reunwrap': round(t_re - t_uv, 2), 'cleanup': round(t_clean - t_re, 2)}
    save_model_cache(key, o, None, meta={'asset': src.data.name, 'geometry_key': key, 'uv1_sha': uv1_sha,
                                         'uv2_method': check['uv2_method'], 'uv_how': how, 'version': MODEL_CACHE_VER,
                                         'check': {k: v for k, v in check.items() if k != 'sec'},
                                         'faces': len(o.data.polygons), 'loops': len(o.data.loops)})
    m = load_model_cache(key, o.data)
    old = o.data
    o.data = m
    bpy.data.meshes.remove(old)
    return _uv_fill(m, UV), how, check


# Shared copy of the model cache in S3 ("<bucket>/<prefix>", set by tools/bake_project.sh): a queue
# worker starts with an empty disk, so without it every bake prepares every model again.
MODEL_CACHE_S3 = os.environ.get('LM_MODEL_CACHE_S3', '')
_shared = {}


def shared_cache(op, key):
    """'hit' / 'miss' / 'ok' from pipeline/model_cache_s3.py; None when there is no shared cache."""
    if not MODEL_CACHE_S3 or _shared.get('off'):
        return None
    import shutil
    import subprocess
    proc = _shared.get('proc')
    t_s3 = time.perf_counter()
    try:
        if proc is None:
            bucket, _, prefix = MODEL_CACHE_S3.partition('/')
            proc = _shared['proc'] = subprocess.Popen(
                [shutil.which('python3') or 'python3', str(Path(__file__).with_name('model_cache_s3.py')),
                 bucket, prefix, str(MODEL_CACHE_DIR), os.environ.get('LM_MODEL_CACHE_S3_WRITE', '0')],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        proc.stdin.write(f'{op} {key}\n'); proc.stdin.flush()
        answer = proc.stdout.readline().strip()
    except OSError as error:
        answer = f'err {error}'
    _shared['secs'] = _shared.get('secs', 0.0) + time.perf_counter() - t_s3
    if not answer or answer.startswith('err'):
        print(f'FURN_LM shared model cache {op} {key}: {answer or "helper exited"}', flush=True)
        if not answer:
            _shared['off'] = True
    counts = report.setdefault('shared_model_cache', {})
    label = f'{op}_{answer.split(" ")[0] or "exit"}'
    counts[label] = counts.get(label, 0) + 1
    return answer


def load_model_cache(key, fresh):
    """Cached cleaned mesh for this model, with the fresh mesh's materials, or None.
    Checked against its meta (faces / loops / UV2 layer) so a mesh and its UV2 never
    get out of step."""
    p = MODEL_CACHE_DIR / f'{key}.blend'
    mp = MODEL_CACHE_DIR / f'{key}.json'
    if not (p.exists() and mp.exists()) and shared_cache('get', key) != 'hit':
        return None
    if not p.exists() or not mp.exists():
        return None
    meta = json.loads(mp.read_text())
    with bpy.data.libraries.load(str(p), link=False) as (src_, dst_):
        dst_.meshes = list(src_.meshes[:1])
    m = dst_.meshes[0] if dst_.meshes else None
    if m is None:
        return None
    if len(m.polygons) != meta.get('faces') or len(m.loops) != meta.get('loops') or UV not in m.uv_layers:
        bpy.data.meshes.remove(m)
        return None
    m.materials.clear()
    for mat in fresh.materials:
        m.materials.append(mat)
    # the slot index per face is kept in an attribute: a mesh saved without materials came
    # back with its material_index collapsed (mc2: 278 -> 131 materials used, wrong shading)
    if 'mc_mat' in m.attributes:
        mi = np.empty(len(m.polygons), np.int32); m.attributes['mc_mat'].data.foreach_get('value', mi)
        if mi.size and mi.max() >= len(m.materials):
            bpy.data.meshes.remove(m)
            return None
        m.polygons.foreach_set('material_index', mi)
        m.attributes.remove(m.attributes['mc_mat'])
    else:
        bpy.data.meshes.remove(m)
        return None
    m.update()
    m.use_fake_user = False
    return m


def copy_loaded(first, fresh):
    """A later placement of a model already loaded from the cache: a copy of that mesh with this placement's
    materials (a product can come in other finishes), i.e. what load_model_cache gives without reading the file
    again (0.11 s a placement: 238 s of BDCG's 2,045). The slots are replaced in place, materials.clear() would
    reset the face material indices. None when the slot count differs (load the file then)."""
    if first is None or len(first.materials) != len(fresh.materials):
        return None
    m = first.copy()
    for i, mat in enumerate(fresh.materials):
        m.materials[i] = mat
    return m


def save_model_cache(key, piece, mw=None, meta=None):
    """Write <key>.blend then <key>.json (the json is the 'complete' marker: a reader
    ignores a blend without it). Both via temp names + rename."""
    MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    m = piece.data.copy()
    if mw is not None:
        transform_mesh(m, mw.inverted())
    mi = np.empty(len(m.polygons), np.int32); m.polygons.foreach_get('material_index', mi)
    ma = m.attributes.get('mc_mat') or m.attributes.new('mc_mat', 'INT', 'FACE')
    ma.data.foreach_set('value', mi)
    m.materials.clear()
    for a in [a.name for a in m.attributes if a.name.startswith('lm_')]:
        m.attributes.remove(m.attributes[a])
    tmp = MODEL_CACHE_DIR / f'{key}.tmp.blend'
    bpy.data.libraries.write(str(tmp), {m}, fake_user=True, compress=False)
    tmp.replace(MODEL_CACHE_DIR / f'{key}.blend')
    tj = MODEL_CACHE_DIR / f'{key}.tmp.json'
    tj.write_text(json.dumps(meta or {'faces': len(m.polygons), 'loops': len(m.loops)}, default=str))
    tj.replace(MODEL_CACHE_DIR / f'{key}.json')
    bpy.data.meshes.remove(m)
    if os.environ.get('LM_MODEL_CACHE_S3_WRITE') == '1':
        shared_cache('put', key)


def reveal(me):
    """Unhide every vertex / edge / face (object mode): edit-mode operators skip hidden ones."""
    for items in (me.vertices, me.edges, me.polygons):
        items.foreach_set('hide', np.zeros(len(items), bool))


# Custom normals are stored relative to each vertex's smooth fan (INT16_2D 'custom_normal'). The weld below joins the
# seams the EDGE_SPLIT modifier cut, so the fans change and the same stored values point elsewhere: BDCG 2026-12-04,
# area shaded > 10 degrees off the source went 0.4 % -> 23 % on the Bolide table top (wedges), 0.5 % -> 16 % on the
# lounge bar (trash-bin triangles), 0.6 % -> 2.9 % on the monitors. The shading normal of every corner rides through
# the clean-up as a plain vector attribute and is set again afterwards.
CORNER_NORMAL_ATTR = 'eb_corner_normal'


def keep_corner_normals(me):
    """Store each corner's shading normal (object mode) before welding / deleting faces."""
    cn = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get('vector', cn)
    a = me.attributes.get(CORNER_NORMAL_ATTR) or me.attributes.new(CORNER_NORMAL_ATTR, 'FLOAT_VECTOR', 'CORNER')
    a.data.foreach_set('vector', cn)


def restore_corner_normals(me):
    """Set the stored corner normals as custom normals again and drop the attribute (object mode)."""
    a = me.attributes.get(CORNER_NORMAL_ATTR)
    if a is None:
        return
    cn = np.empty(len(me.loops) * 3, np.float32)
    a.data.foreach_get('vector', cn)
    me.attributes.remove(a)
    if len(me.loops):
        me.normals_split_custom_set(cn.reshape(-1, 3))


def transform_mesh(me, M):
    """me.transform(M) and, for a mirror, flip_normals(), with every corner keeping its shading normal (object mode).
    Custom normals are stored relative to each corner's fan, and a mirror turns the handedness of that frame, so the same
    stored values point elsewhere afterwards: BDCG computer desk (placed mirrored, x scale -0.015), 0.5 % -> 87 % of its
    top shaded > 25 degrees off (wedges in its reflection, 2026-12-04). The corner normals ride through as vectors and
    go through the normal matrix (inverse transpose), which also covers non-uniform scale. A rotation with a uniform
    positive scale keeps every fan's frame, so it needs no carrying."""
    m3 = np.array(M.to_3x3(), np.float64)
    g = m3.T @ m3
    s2 = float(np.trace(g)) / 3
    plain = M.determinant() > 0 and np.allclose(g, s2 * np.eye(3), rtol=0, atol=1e-6 * s2)
    if not plain:
        keep_corner_normals(me)
    me.transform(M)
    if M.determinant() < 0:
        me.flip_normals()   # a mirror reverses the winding; corner attributes move with their corners
    if plain:
        return
    a = me.attributes[CORNER_NORMAL_ATTR]
    cn = np.empty(len(me.loops) * 3, np.float32)
    a.data.foreach_get('vector', cn)
    cn = cn.reshape(-1, 3) @ np.linalg.inv(m3).astype(np.float32)     # rows: n @ inv(M) = (inv(M)^T n)^T
    cn /= np.maximum(np.linalg.norm(cn, axis=1, keepdims=True), 1e-12)
    a.data.foreach_set('vector', cn.ravel())
    restore_corner_normals(me)


def _model_side(me):
    """Expected lightmap side (texels) of one model: its surface at PX_PER_CM, at least MIN_TEXELS_PER_FACE per face."""
    area_cm2 = sum(p.area for p in me.polygons) * UNIT_CM * UNIT_CM
    need = len(me.polygons) * MIN_TEXELS_PER_FACE / (PX_PER_CM ** 2)
    return min(TILE - 16, math.sqrt(max(area_cm2, need)) * PX_PER_CM)


def uv_channels(me):
    """(channel 1, channel 2) layer names by position: the model's first two UV layers (glTF TEXCOORD_0 / 1).
    Not by name: the glTF import calls channel 2 'UVMap.001', the upload's Blender file 'ArchiFurnitureUV'.
    The upload (render-package-fast modeling/bake/uvs.py) makes channel 2 from a checked channel 1. Older uploads
    carry a plain copy of channel 1 there (all 8 models of YxXHHCIEC73E96173EF4CA2, 2026-12-07, with 580-89,088
    overlapping faces): no lightmap UV of its own, so channel 2 is None and channel 1 decides."""
    names = [l.name for l in me.uv_layers if l.name not in (UV, MODEL_UV)][:2]
    if len(names) < 2:
        return (names[0] if names else None), None
    a = np.empty(len(me.loops) * 2, np.float32)
    b = np.empty_like(a)
    me.uv_layers[names[0]].data.foreach_get('uv', a)
    me.uv_layers[names[1]].data.foreach_get('uv', b)
    return names[0], (None if np.array_equal(a, b) else names[1])


def lightmap_uv(piece, stored=None, force=False):
    """UV2 for one furniture piece in 0-1. Returns (fill, method, check).

    stored (flat UV array) = UV2 made earlier for this model: used as is ('stored').

    The model's channel 2 (uv_channels, 'channel2'; also not squeezed along one axis), else
    channel 1 ('own'), is copied when it is clean: inside 0-1 and no overlapping faces. Channel 2 stays as the upload
    packed it; channel 1 is re-packed.
    Only otherwise (tiling coordinates past 1 like SKP, or overlaps) it is re-unwrapped:
    auto charts, else Smart UV with margin 0, then packed. (Smart UV's island_margin is
    added around EVERY island; on dense cloth a 0.02 margin left 0.1% of the square for
    the mesh.) The result is kept in the model cache (prepare_model), so the next bake
    skips this step.
    Layer names are read before any layer is added: bpy layer references go stale
    when the collection grows.
    """
    me = piece.data
    reveal(me)
    render_name = next((l for l in me.uv_layers if l.active_render), me.uv_layers[0] if me.uv_layers else None)
    render_name = render_name.name if render_name else None
    # Room for SimpleBake / UV2_Model (8 layers at most): extra layers go from the end, never the render UV or
    # the two channels (a render UV at the end used to stop the trim, and the next layer.new() failed).
    keep = {render_name, *[l.name for l in me.uv_layers[:2]]}
    while len(me.uv_layers) >= 6:
        drop = next((l.name for l in reversed(me.uv_layers) if l.name not in keep), None)
        if drop is None:
            break
        me.uv_layers.remove(me.uv_layers[drop])
    bpy.ops.object.select_all(action='DESELECT')
    piece.select_set(True)
    bpy.context.view_layer.objects.active = piece
    check = {'oob_loops': None, 'overlap_faces': None}
    if stored is not None:
        me.uv_layers.new(name=UV)
        me.uv_layers[UV].data.foreach_set('uv', stored)
        ok, fill, degen = uv2_usable(me, UV)
        if ok:
            me.uv_layers.active = me.uv_layers[UV]
            if render_name is not None and render_name in me.uv_layers:
                me.uv_layers[render_name].active_render = True
            return _uv_fill(me, UV), 'stored', check
        check['stored_rejected'] = {'fill': round(fill, 4), 'degenerate': round(degen, 3)}
        me.uv_layers.remove(me.uv_layers[UV])
    # Channel 2 (TEXCOORD_1) first, then channel 1: the first clean one is copied. Channel 2 is used as it is
    # (the upload packed it); channel 1 is re-packed.
    first, second = uv_channels(me) if not force else (None, None)
    for name, how, pre, key in ((second, 'channel2', 'ch2_', 'ch2_'), (first, 'own', '', 'own_')):
        if name is None:
            continue
        clean, oob, overlap = render_uv_check(piece, name)
        check.update({f'{pre}oob_loops': oob, f'{pre}overlap_faces': overlap})
        if clean:
            ok, fill, degen = uv2_usable(me, name)
            check[f'{key}fill'], check[f'{key}degenerate'] = round(fill, 4), round(degen, 3)
        if clean and ok and how == 'channel2':
            # channel 1 follows the textures; a channel 2 of its own can be squeezed along one axis, which the
            # area checks in prepare_model do not see on a uniform placement (stripes in the lightmap)
            an = uv_aniso_share(me, name)
            check['ch2_aniso'] = round(an, 3)
            ok = an <= ANISO_MAX
        if clean and ok:
            buf = np.empty(len(me.loops) * 2, np.float32)
            me.uv_layers[name].data.foreach_get('uv', buf)
            me.uv_layers.new(name=UV)
            me.uv_layers[UV].data.foreach_set('uv', buf)
            me.uv_layers.active = me.uv_layers[UV]
            if how == 'channel2':
                # The upload packed channel 2 as the model's lightmap UV (render-package-fast modeling/bake/uvs.py):
                # use it as it is, no second pack.
                check[f'{key}repack'] = 'skipped'
            else:
                # Channel 1 keeps the modeller's layout (24-55% of the square on uploaded models).
                # Same islands, re-packed so the lightmap uses the whole square.
                try:
                    check[f'{key}repack'] = auto_chart.repack(piece, UV, _model_side(me), margin_px=2)
                except Exception as ex:   # a packer error: unwrap below
                    check[f'{key}repack_error'] = str(ex)[:200]
                    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
                        bpy.ops.object.mode_set(mode='OBJECT')
                    me.uv_layers.remove(me.uv_layers[UV])
                    continue
            fill = _uv_fill(me, UV)
            if auto_chart.UV_PACKER == 'xatlas' and 0.05 < fill < auto_chart.XATLAS_BELOW:
                check[f'{key}xatlas'] = auto_chart.xatlas_improve(piece, UV, _model_side(me), fill)
                fill = _uv_fill(me, UV)
            check[f'{key}repacked_fill'] = round(fill, 4)
            if 0.05 < fill <= 1.0:
                buf = np.empty(len(me.loops) * 2, np.float32)
                me.uv_layers[UV].data.foreach_get('uv', buf)
                me.uv_layers[UV].data.foreach_set('uv', np.clip(buf, 0, 1))
                if render_name is not None:
                    me.uv_layers[render_name].active_render = True
                return fill, how, check
            me.uv_layers.remove(me.uv_layers[UV])   # pack failed: try the next channel, else unwrap below
    me.uv_layers.new(name=UV)
    me.uv_layers.active = me.uv_layers[UV]
    # Auto unwrap (auto_chart.py): charts grown over the surface, one LSCM island per
    # chart, scales averaged, UVPackmaster pack. Bed test: UV fill 0.0-0.12 with Smart UV
    # + Blender pack -> 0.49-0.73. Smart UV stays as the fallback.
    if AUTO_CHART:
        side = _model_side(me)
        try:
            info = auto_chart.unwrap(piece, UV, side, margin_px=2)
            fill = _uv_fill(me, UV)
            if auto_chart.UV_PACKER == 'xatlas' and 0.05 < fill < auto_chart.XATLAS_BELOW:
                info['xatlas'] = auto_chart.xatlas_improve(piece, UV, side, fill)
                fill = _uv_fill(me, UV)
            check['auto_chart'] = {**info, 'fill': round(fill, 4), 'side_px': round(side)}
            # fill > 1: charts overlap outside the square (a pack that did not run); clamping them
            # would flatten the faces onto the border, so fall back to Smart UV instead
            if 0.05 < fill <= 1.0:
                buf = np.empty(len(me.loops) * 2, np.float32)
                me.uv_layers[UV].data.foreach_get('uv', buf)
                me.uv_layers[UV].data.foreach_set('uv', np.clip(buf, 0, 1))
                if render_name is not None and render_name in me.uv_layers:
                    me.uv_layers[render_name].active_render = True
                return fill, 'reunwrap', check
        except Exception as ex:
            check['auto_chart_error'] = str(ex)[:200]
            if bpy.context.object and bpy.context.object.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=1.15192, island_margin=0.0, scale_to_bounds=False)
    _pack_active()
    bpy.ops.object.mode_set(mode='OBJECT')
    before = _uv_fill(me, UV)
    keep = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[UV].data.foreach_get('uv', keep)
    _grow_small_islands(piece)
    # The grow re-pack gives every island a FRACTION margin (up to 0.05). On pieces with
    # thousands of islands the margins took the whole square and packed the mesh to ~0
    # (73 pieces at fill 0.0: pendant, plant, hat baked black). Keep the plain pack then.
    after = _uv_fill(me, UV)
    check['grow_fill'] = [round(before, 4), round(after, 4)]
    if after < 0.5 * before:
        me.uv_layers[UV].data.foreach_set('uv', keep)
    best, how = _uv_fill(me, UV), 'reunwrap'
    _, _, check['reunwrap_degenerate'] = uv2_usable(me, UV)
    me.uv_layers.active = me.uv_layers[UV]
    # clamp into 0-1 (pack can leave islands a hair outside)
    buf = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[UV].data.foreach_get('uv', buf)
    me.uv_layers[UV].data.foreach_set('uv', np.clip(buf, 0, 1))
    if render_name is not None and render_name in me.uv_layers:
        me.uv_layers[render_name].active_render = True
    return best, how, check


def record_skipped(name, reason):
    """Append a product left out of the bake to skipped_models.json (the queue consumer turns it into warnings).
    EB_SKIPPED_MODELS names the file (tools/bake_project.sh); without it the file lands next to the item reports."""
    path = Path(os.environ.get('EB_SKIPPED_MODELS') or OUT / 'skipped_models.json')
    try:
        items = json.loads(path.read_text()) if path.exists() else []
    except ValueError:
        items = []
    import re
    entry = {'name': re.sub(r'\.\d{3}$', '', name.split(':')[-1]), 'reason': reason}
    if entry not in items:
        items.append(entry)
    path.write_text(json.dumps(items, ensure_ascii=False, indent=1))


def unwrap():
    if not HIGH:
        # face budget of the low mode only (render-package-fast modeling/bake/policy.py)
        sys.path.insert(0, bake_dir)
        from policy import target_polygons
    bpy.ops.wm.open_mainfile(filepath=str(Path(space_work) / 'space_unwrap.blend'))
    scene = bpy.data.scenes['Scene']
    tick('open')
    srcs, instancers = sources(scene)
    ratios, budget = face_plan(srcs)
    tick('face_budget', **budget, decimated=len(ratios))
    light_memo = {}          # (model cache key, ratio) -> simplified mesh in scale space, shared by placements
    loaded = {}              # model cache key -> the cached mesh as loaded (scale space), copied for later placements
    for o in {s[1] for s in srcs}:
        for m in o.modifiers:
            if m.type == 'SOLIDIFY' or (m.type == 'NODES' and 'fur' in m.name.lower()):
                m.show_render = m.show_viewport = False
    depsgraph = bpy.context.evaluated_depsgraph_get()
    depsgraph.update()
    parts = {k: [] for k in OBJECTS}
    per_item, per_uv = [], []
    lights = [o.matrix_world.translation.copy() for o in scene.objects
              if o.type == 'LIGHT' and o.name.startswith('main_light') and not o.hide_render]
    lamps = []
    for name, src, mw in srcs:
        known = set(scene.objects)
        n_uv, n_item = len(per_uv), len(per_item)
        lens = {k: len(v) for k, v in parts.items()}
        phase = 'model_prepare_failed'
        # whole time of this source (FURN_UV secs), split into the steps below (FURN_T); the old secs only covered the
        # piece loop after prepare_model, so a model prepared from scratch looked as fast as a cached one
        t_src = time.perf_counter()
        st = {'cache': 'none'}
        s3_before = _shared.get('secs', 0.0)
        try:
            ev = src.evaluated_get(depsgraph)
            me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=depsgraph)
            st['eval'] = time.perf_counter() - t_src
            ckey, ukey = model_cache_key(me, mw, 'both') if (HIGH and MODEL_CACHE) else (None, None)
            st['key'] = time.perf_counter() - t_src - st['eval']
            prepared = None
            ratio = ratios.get(name)
            if ckey:
                # Model work happens in 'scale space' (local x |scale|): the same for every
                # placement of the model, so the clean-up result does not depend on where the
                # piece stands. Rotation / location / mirroring are applied afterwards.
                from mathutils import Matrix
                sc = mw.to_scale()
                S = Matrix.Diagonal((abs(sc.x), abs(sc.y), abs(sc.z), 1.0))
                place = mw @ S.inverted()
                memo = light_memo.get((ckey, ratio)) if ratio else None
                if memo is not None:
                    # a repeated product: copy the simplified mesh made for its first placement
                    bpy.data.meshes.remove(me)
                    o = bpy.data.objects.new(name[:50] + '_lm', memo.copy())
                    scene.collection.objects.link(o)
                    prepared = (_uv_fill(o.data, UV), 'model_cache', {'face_budget': round(ratio, 3)})
                else:
                    tc = time.perf_counter()
                    cached = copy_loaded(loaded.get(ckey), me)
                    st['cache'] = 'memory' if cached is not None else st['cache']
                    if cached is None:
                        local = (MODEL_CACHE_DIR / f'{ckey}.blend').exists() and (MODEL_CACHE_DIR / f'{ckey}.json').exists()
                        cached = load_model_cache(ckey, me)
                        st['cache'] = ('local' if local else 's3') if cached is not None else 'miss'
                        if cached is None and ukey != ckey and ANY_PACKER_CACHE:
                            # The same model prepared while UVPackmaster packed UV2 (its key has no packer name): the
                            # cleaned mesh and the checked UV2 are as good, only another packer laid the islands out.
                            # Switching LM_UV_PACKER to glim missed every one of them (prod BDCG 2026-12-10:
                            # 207 models prepared again, furn_unwrap 4302 s).
                            cached = load_model_cache(ukey, me)
                            st['cache'] = 'uvpm' if cached is not None else 'miss'
                        if cached is not None:
                            loaded[ckey] = cached.copy()
                    st['load'] = time.perf_counter() - tc
                    if cached is None:
                        transform_mesh(me, S)   # only the fresh mesh is used (prepare_model); a cached one replaces it
                    o = bpy.data.objects.new(name[:50] + '_lm', me if cached is None else cached)
                    scene.collection.objects.link(o)
                    if cached is not None:
                        bpy.data.meshes.remove(me)
                        prepared = (_uv_fill(o.data, UV), 'model_cache', {})
                    else:
                        tp = time.perf_counter()
                        prepared = prepare_model(o, src, ckey, aniso=non_uniform(mw))
                        st['prepare'] = time.perf_counter() - tp
                    if ratio:
                        # simplify after the clean-up / UV2 (the cache keeps the full model); the collapse keeps
                        # UV2 on the kept vertices, so the lightmap layout stays valid
                        decimate(o, ratio)
                        prepared = (_uv_fill(o.data, UV), prepared[1], {**prepared[2], 'face_budget': round(ratio, 3)})
                        light_memo[(ckey, ratio)] = o.data.copy()
                me = o.data
                transform_mesh(me, place)   # a mirrored placement also reverses the winding
                before = len(me.polygons)
            else:
                transform_mesh(me, mw)   # a mirrored transform also reverses the winding
                o = bpy.data.objects.new(name[:50] + '_lm', me)
                scene.collection.objects.link(o)
                before = len(me.polygons)
                bpy.ops.object.select_all(action='DESELECT')
                o.select_set(True)
                bpy.context.view_layer.objects.active = o
                keep_corner_normals(me)
                bpy.ops.object.mode_set(mode='EDIT')
                bpy.ops.mesh.select_all(action='SELECT')
                bpy.ops.mesh.remove_doubles(threshold=1e-4)
                bpy.ops.object.mode_set(mode='OBJECT')
                restore_corner_normals(me)
                if ratio:
                    decimate(o, ratio)
            if not HIGH and len(me.polygons) > target_polygons(before, light=True):
                target = target_polygons(before, light=True)
                dec = o.modifiers.new('decimate', 'DECIMATE')
                dec.ratio = target / len(me.polygons)
                bpy.ops.object.modifier_apply(modifier=dec.name)
            if mark_lamps(o, lights):
                lamps.append(name)
            reasons = {} if HIGH else {i: special_reason(s.material) for i, s in enumerate(o.material_slots)}
            special_idx = {i for i, r in reasons.items() if r}
            pieces = {'Furniture_High' if HIGH else 'Furniture_Lightmap': o}
            if special_idx:
                bm = bmesh.new()
                bm.from_mesh(o.data)
                sel = [f for f in bm.faces if f.material_index in special_idx]
                if len(sel) == len(bm.faces):
                    bm.free()
                    pieces = {'Furniture_Special': o}
                elif sel:
                    bm.free()
                    bpy.ops.object.mode_set(mode='EDIT')
                    bpy.ops.mesh.select_all(action='DESELECT')
                    bpy.ops.object.mode_set(mode='OBJECT')
                    for p in o.data.polygons:
                        p.select = p.material_index in special_idx
                    bpy.ops.object.mode_set(mode='EDIT')
                    bpy.ops.mesh.separate(type='SELECTED')
                    bpy.ops.object.mode_set(mode='OBJECT')
                    sp = next(x for x in bpy.context.selected_objects if x != o)
                    pieces['Furniture_Special'] = sp
                else:
                    bm.free()
            phase = 'uv_failed'
            for kind, piece in pieces.items():
                tu = time.perf_counter()
                if prepared is not None and kind == 'Furniture_High':
                    piece.data.uv_layers.active = piece.data.uv_layers[UV]
                    fill, how, check = prepared
                else:
                    stored = stored_uv2(src, piece) if HIGH else None
                    fill, how, check = lightmap_uv(piece, stored)
                    if HIGH and how != 'stored':
                        save_uv2(src, piece)
                st['uv'] = st.get('uv', 0.0) + time.perf_counter() - tu
                secs = round(time.perf_counter() - t_src, 2)
                print('FURN_UV', len(per_item), name[:40], kind, len(piece.data.polygons), how, round(fill, 3),
                      check, secs, flush=True)
                area = sum(p.area for p in piece.data.polygons) * UNIT_CM * UNIT_CM
                # block sized by the real UV fill, and at least MIN_TEXELS_PER_FACE texels per
                # face: the bed (353k faces) got 0.26 texel per face, so neighbours shared
                # texels and dark ones bled in as black triangles. (block side = sqrt(this) * density)
                need = len(piece.data.polygons) * MIN_TEXELS_PER_FACE / (PX_PER_CM ** 2)
                parts[kind].append((piece, max(area / max(fill, .02), need)))
                # 'reunwrap' entries are the ones whose new UV2 has to be written back to S3.
                per_uv.append({'name': name, 'part': kind, 'uv': how, 'fill': round(fill, 3), 'secs': secs, **check})
            per_item.append({'name': name, 'faces_in': before, 'faces_out': sum(len(p.data.polygons) for p in pieces.values()),
                             'special': sorted({r for r in reasons.values() if r})})
            st['s3'] = _shared.get('secs', 0.0) - s3_before
            st['total'] = time.perf_counter() - t_src
            if isinstance(prepared, tuple) and isinstance(prepared[2], dict) and 'sec' in prepared[2]:
                st['prepare_steps'] = prepared[2]['sec']
            print('FURN_T', json.dumps({'name': name[:60], 'faces': before, 'how': (prepared or (0, how))[1],
                                        **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items()}}),
                  flush=True)
        except Exception as ex:
            # One broken product must not fail the whole bake: drop its pieces and record it (skipped_models.json).
            print('FURN_SKIP', name[:60], phase, repr(ex)[:300], flush=True)
            if bpy.context.object and bpy.context.object.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            for extra in [x for x in scene.objects if x not in known]:
                bpy.data.objects.remove(extra, do_unlink=True)
            del per_uv[n_uv:], per_item[n_item:]
            for k, n in lens.items():
                del parts[k][n:]
            record_skipped(name, phase)
    for m in loaded.values():
        bpy.data.meshes.remove(m)
    for inst in instancers:
        inst.hide_render = True   # realised above
    for _, src, _ in srcs:
        src.hide_render = True
    dump = bpy.data.objects.get('dump')
    if dump:
        for o in [dump] + list(dump.children_recursive):
            o.hide_render = True
    tick('items', items=len(per_item), instances=len(instancers),
         faces_in=sum(p['faces_in'] for p in per_item), faces_out=sum(p['faces_out'] for p in per_item),
         special_items=sum(1 for p in per_item if p['special']), lights=len(lights), lamps=lamps)
    high_parts = parts.get('Furniture_High', [])
    if (os.environ.get('LM_CROSS_COPLANAR', '1') == '1'
            and sum(len(piece.data.polygons) for piece, _ in high_parts) > BMESH_MAX_FACES):
        # The joined BMesh pass cannot fit. Check crossing beams while pieces are still separate.
        from ceiling_ties import separate_crossed_beams
        report['crossed_beams'] = separate_crossed_beams(piece for piece, _ in high_parts)
        print('FURN_LM crossed beams separated:', report['crossed_beams'], flush=True)
    packing = {}
    for kind, plist in parts.items():
        if not plist:
            continue
        tile = OBJECTS[kind][1]
        # area is already surface / UV fill, so the square side is sqrt(area) * density.
        place, n, density = block_pack([a * .6 for _, a in plist], tile, SPECIAL_PX_PER_CM if kind == 'Furniture_Special' else PX_PER_CM)
        for i, (piece, _) in enumerate(plist):
            t, px, py, s = place[i]
            # piece id per face: a later re-pack (lm_repack.py) works per piece on the
            # deduplicated unwrap blend without re-loading / de-duplicating (~8 of 10 min)
            pa = piece.data.attributes.get('lm_piece') or piece.data.attributes.new('lm_piece', 'INT', 'FACE')
            pa.data.foreach_set('value', [i] * len(piece.data.polygons))
            uv = np.empty(len(piece.data.loops) * 2, dtype=np.float32)
            piece.data.uv_layers[UV].data.foreach_get('uv', uv)
            if HIGH and MODEL_CACHE:
                # keep the model's own UV2 next to the atlas UV: 'SimpleBake' becomes the
                # scene atlas (= UV3, scale / offset only), UV2_Model stays as cached
                if MODEL_UV not in piece.data.uv_layers:
                    piece.data.uv_layers.new(name=MODEL_UV)
                piece.data.uv_layers[MODEL_UV].data.foreach_set('uv', uv)
                piece.data.uv_layers.active = piece.data.uv_layers[UV]
            uv = uv.reshape(-1, 2) * (s / tile)
            # UDIM grid: 10 tiles per row. u >= 10 is not a UDIM tile, so tiles past
            # the 10th were never baked and came out black.
            uv[:, 0] += t % 10 + px / tile
            uv[:, 1] += t // 10 + py / tile
            piece.data.uv_layers[UV].data.foreach_set('uv', uv.ravel())
        bpy.ops.object.select_all(action='DESELECT')
        for piece, _ in plist:
            piece.select_set(True)
        bpy.context.view_layer.objects.active = plist[0][0]
        bpy.ops.object.join()
        joined = bpy.context.view_layer.objects.active
        joined.name = kind
        joined.modifiers.clear()
        joined.data.uv_layers.active = joined.data.uv_layers[UV]
        packing[kind] = {'tiles': n, 'px_per_cm': round(density, 3), 'faces': len(joined.data.polygons),
                         'pieces': len(plist)}
    tick('pack', packing=packing)
    hi = bpy.data.objects.get('Furniture_High')
    if HIGH and hi is not None:
        # Geometry-changing steps belong to unwrap: a normal rebake then never touches
        # the mesh, so the web export only rewrites the sheets (no 3.9M-face glb).
        # per-model clean-up already ran (model cache): only exact copies ACROSS models
        # (two placements on the same spot) are left for the joined mesh (numpy, ~2 s)
        # Deleting, splitting (coplanar push) and reversing faces changes the smooth fans of the faces next to them
        # as the model-stage weld does: corner normals ride through as vectors until after orient_open_side.
        keep_corner_normals(hi.data)
        report['duplicate_faces_removed'] = remove_duplicate_faces(hi, coplanar=not MODEL_CACHE,
                                                                   cross_piece_only=MODEL_CACHE)
        tick('dedup', removed=report['duplicate_faces_removed'])
        if os.environ.get('LM_NO_ORIENT') == '1':
            # per-face flips (one ray each side) turned single triangles inward: 48 % of
            # the 'front black, back lit' area of the 1024 run (pillows 99.9 %, sofa
            # cushions 78-98 %). Keep the model's own winding; inside-out parts are
            # handled per region by orient_probe.py before the bake.
            att = hi.data.attributes.get('lm_oriented') or hi.data.attributes.new('lm_oriented', 'BOOLEAN', 'FACE')
            att.data.foreach_set('value', [False] * len(hi.data.polygons))
            report['oriented_faces'] = 0
        else:
            report['oriented_faces'] = orient_open_side(hi, scene)
        restore_corner_normals(hi.data)
        tick('oriented', oriented_faces=report['oriented_faces'])
        report['buried_faces'] = mark_buried(hi)
        tick('buried', buried_faces=report['buried_faces'])
    (OUT / f'report_furn_items{SUFFIX}.json').write_text(json.dumps(per_item, indent=1))
    (OUT / f'report_furn_uv{SUFFIX}.json').write_text(json.dumps(per_uv, indent=1))
    bpy.ops.wm.save_as_mainfile(filepath=str(WORK / f'furn_unwrap{SUFFIX}.blend'))
    tick('saved')


# ---------------------------------------------------------------- bake
def gpu(scene):
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'CUDA'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == 'CUDA'
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'GPU'
    lim = os.environ.get('LM_TEX_LIMIT')   # e.g. '256': textures barely matter for irradiance
    if lim:
        scene.cycles.texture_limit_render = lim


def emission_override(obj, which, skip_engine=False):
    """Route alpha or roughness/metal into an Emission shader so EMIT bakes it. Returns undo list."""
    undo = []
    for slot in obj.material_slots:
        mat = slot.material
        found = _surface_shader(mat)
        s = pbr_sockets(mat) if mat else None
        if not found or not s:
            continue
        if skip_engine and s[3].type == 'GROUP':
            continue
        out, shader = found
        tree = mat.node_tree
        em = tree.nodes.new('ShaderNodeEmission')
        em.inputs['Strength'].default_value = 1
        made = [em]

        def feed(sock_ch, target):
            sock, ch = sock_ch
            if sock.is_linked:
                src = sock.links[0].from_socket
                if ch and sock.name == 'ROME':
                    sep = tree.nodes.new('ShaderNodeSeparateColor')
                    made.append(sep)
                    tree.links.new(src, sep.inputs[0])
                    src = sep.outputs[ch]
                tree.links.new(src, target)
            else:
                v = sock.default_value
                target.default_value = float(v[ch] if hasattr(v, '__len__') else v)
        if which == 'alpha':
            rgb = tree.nodes.new('ShaderNodeCombineColor')
            made.append(rgb)
            feed(s[0], rgb.inputs[0])              # R = opacity
            la = tree.nodes.new('ShaderNodeAttribute'); la.attribute_name = 'lamp_mask'
            made.append(la)
            tree.links.new(la.outputs['Fac'], rgb.inputs[1])   # G = ceiling-lamp mask
            lb = tree.nodes.new('ShaderNodeAttribute'); lb.attribute_name = 'lm_buried'
            made.append(lb)
            tree.links.new(lb.outputs['Fac'], rgb.inputs[2])   # B = buried face
        else:  # roughness -> G, metal -> B (glTF metallicRoughness layout)
            rgb = tree.nodes.new('ShaderNodeCombineColor')
            made.append(rgb)
            rgb.inputs[0].default_value = 1.0
            feed(s[1], rgb.inputs[1])
            feed(s[2], rgb.inputs[2])
        tree.links.new(rgb.outputs[0], em.inputs['Color'])
        old = out.inputs['Surface'].links[0].from_socket
        tree.links.new(em.outputs[0], out.inputs['Surface'])
        undo.append((tree, out, old, made))
    return undo


def undo_override(undo):
    for tree, out, old, made in undo:
        tree.links.new(old, out.inputs['Surface'])
        for n in made:
            tree.nodes.remove(n)


def engine_opacity_override():
    """Make every GLTF_NODE material emit the engine's own effective opacity.

    PBR_shader_001 does not use AP as alpha directly: Principled Alpha is
    ColorRamp(AP) + min(Transmission, 0.2), and AP == 0 is a hole (Transparent).
    Bake exactly that by feeding it into an Emission at the group output.
    Returns an undo callable.
    """
    g = bpy.data.node_groups.get('PBR_shader_001')
    if g is None:
        return lambda: None
    out = next(n for n in g.nodes if n.type == 'GROUP_OUTPUT')
    sock = out.inputs['PBR Shader']
    old = sock.links[0].from_socket if sock.is_linked else None
    principled = next(n for n in g.nodes if n.type == 'BSDF_PRINCIPLED')
    alpha_src = principled.inputs['Alpha'].links[0].from_socket
    hole = next(n for n in g.nodes if n.type == 'GROUP' and n.node_tree and n.node_tree.name == 'Transmission_IOR')
    em = g.nodes.new('ShaderNodeEmission')
    inv = g.nodes.new('ShaderNodeMath')
    inv.operation = 'SUBTRACT'
    inv.inputs[0].default_value = 1.0
    mul = g.nodes.new('ShaderNodeMath')
    mul.operation = 'MULTIPLY'
    mul.use_clamp = True
    g.links.new(hole.outputs['isHole'], inv.inputs[1])
    g.links.new(alpha_src, mul.inputs[0])
    g.links.new(inv.outputs[0], mul.inputs[1])
    made = [em, inv, mul]
    result = mul.outputs[0]
    # Glass branch: Glass_Fac (metal, low roughness, AP < 0.95) mixes in a clear
    # glass shader; count it as see-through (opacity -> 10%).
    glass = next((n for n in g.nodes if n.type == 'GROUP' and n.node_tree
                  and n.node_tree.name.startswith('Glass_Fac')), None)
    if glass is not None:
        clamp = g.nodes.new('ShaderNodeClamp')
        keep = g.nodes.new('ShaderNodeMath')
        keep.operation = 'MULTIPLY_ADD'   # 1 - 0.9 * fac
        keep.inputs[1].default_value = -0.9
        keep.inputs[2].default_value = 1.0
        mul2 = g.nodes.new('ShaderNodeMath')
        mul2.operation = 'MULTIPLY'
        g.links.new(glass.outputs[0], clamp.inputs['Value'])
        g.links.new(clamp.outputs[0], keep.inputs[0])
        g.links.new(result, mul2.inputs[0])
        g.links.new(keep.outputs[0], mul2.inputs[1])
        result = mul2.outputs[0]
        made += [clamp, keep, mul2]
    # G channel = ceiling-lamp face mask (face attribute, readable inside the group).
    attr = g.nodes.new('ShaderNodeAttribute'); attr.attribute_name = 'lamp_mask'
    comb = g.nodes.new('ShaderNodeCombineColor')
    bur = g.nodes.new('ShaderNodeAttribute'); bur.attribute_name = 'lm_buried'
    g.links.new(result, comb.inputs[0])
    g.links.new(attr.outputs['Fac'], comb.inputs[1])
    g.links.new(bur.outputs['Fac'], comb.inputs[2])   # B = buried face (inside another piece)
    made += [attr, comb, bur]
    result = comb.outputs[0]
    g.links.new(result, em.inputs['Color'])
    g.links.new(em.outputs[0], sock)

    def undo():
        if old is not None:
            g.links.new(old, sock)
        for n in made:
            g.nodes.remove(n)
    return undo


# AO = short contact AO only; the broad light-direction shadow is its own SHADOW bake.
AO_DISTANCE = float(os.environ.get('LM_AO_DISTANCE', 1.0))   # 10 units = 1 m: 10 cm reach
AO_SAMPLES = int(os.environ.get('LM_AO_SAMPLES', 12))  # sweep 12/16/24/32/128: cleaned sheet noise within ~5 %
SHADOW_SAMPLES = int(os.environ.get('LM_SHADOW_SAMPLES', 12))  # sweep 12/16/24/32/128: cleaned sheet noise within ~5 %
BAKE_MARGIN = 16
LAMP_COLOR = (1.0, 0.93, 0.82)


def world_sun_sampling(scene):
    """The sun is a 2-degree disc inside the world shader (RE_IndependentSun); the
    Sun lamp is hidden with ~0 energy. A fine manual world map lets Cycles sample it."""
    w = scene.world
    w.cycles.sampling_method = 'MANUAL'
    w.cycles.sample_map_resolution = 4096


SUN_GAIN = float(os.environ.get('LM_SUN_GAIN', 7.0))     # was 10 (user: 30 % weaker)
WORLD_GAIN = int(os.environ.get('LM_WORLD_GAIN', 2))      # whole world (HDRI sky + sun) x2


def boost_world(scene):
    """Bake only: world output x WORLD_GAIN (Add Shader of the world shader with itself;
    an integer factor because shaders cannot be multiplied by a value)."""
    tree = scene.world.node_tree if scene.world else None
    out = next((n for n in tree.nodes if n.type == 'OUTPUT_WORLD' and n.is_active_output), None) if tree else None
    if out is None or WORLD_GAIN <= 1 or not out.inputs['Surface'].is_linked:
        return 1
    src = out.inputs['Surface'].links[0].from_socket
    for _ in range(WORLD_GAIN - 1):
        add = tree.nodes.new('ShaderNodeAddShader')
        tree.links.new(src, add.inputs[0])
        tree.links.new(out.inputs['Surface'].links[0].from_socket, add.inputs[1])
        tree.links.new(add.outputs[0], out.inputs['Surface'])
    return WORLD_GAIN


def boost_sun(scene):
    """Bake only: multiply the world sun disc (ENVIRONMENT > RE_IndependentSun_Emission)
    by SUN_GAIN. Measured on the camera view, world only (sun_gain_probe.py): gain 1
    brightened 0.1% of pixels by > 0.1, gain 10 brightened 18%, gain 30 79%.
    The source blend is never saved with it (bake saves furn_baked*.blend only)."""
    g = bpy.data.node_groups.get('ENVIRONMENT')
    em = g.nodes.get('RE_IndependentSun_Emission') if g else None
    if em is None or SUN_GAIN == 1.0:
        return None
    s = em.inputs['Strength']
    if s.is_linked:
        mul = g.nodes.new('ShaderNodeMath')
        mul.operation = 'MULTIPLY'
        mul.inputs[1].default_value = SUN_GAIN / max(WORLD_GAIN, 1)
        g.links.new(s.links[0].from_socket, mul.inputs[0])
        g.links.new(mul.outputs[0], s)
    else:
        s.default_value *= SUN_GAIN / max(WORLD_GAIN, 1)
    return SUN_GAIN


WINDOW_GAIN = float(os.environ.get('LM_WINDOW_GAIN', 4.0))
WINDOW_COLOR = (1.0, 0.97, 0.92)
WINDOW_OFFSET = float(os.environ.get('LM_WINDOW_OFFSET', 2.5))   # 25 cm into the room


def add_window_lights(scene):
    """Bake only: a real area light on every window portal (RE_WindowPortal*).

    Portals only guide world sampling and emit nothing. The added light has the
    portal's size and direction, sits WINDOW_OFFSET in front of it (clear of the
    window frame and glass) and its radiance is WINDOW_GAIN x the ceiling lights'.
    """
    if WINDOW_GAIN <= 0:
        return 0
    ref = []
    for o in scene.objects:
        d = o.data if o.type == 'LIGHT' else None
        if d and d.type == 'AREA' and not d.cycles.is_portal and o.name.startswith('main_light') and not o.hide_render:
            sx, sy, _ = o.matrix_world.to_scale()
            ref.append(d.energy / (math.pi * d.size * sx * (d.size_y if d.shape in ('RECTANGLE', 'ELLIPSE') else d.size) * sy))
    radiance = WINDOW_GAIN * (float(np.median(ref)) if ref else 0.04)
    n = 0
    for o in list(scene.objects):
        d = o.data if o.type == 'LIGHT' else None
        if not (d and d.type == 'AREA' and d.cycles.is_portal and o.name.startswith('RE_WindowPortal')):
            continue
        sx, sy, _ = o.matrix_world.to_scale()
        w, h = d.size * sx, (d.size_y if d.shape in ('RECTANGLE', 'ELLIPSE') else d.size) * sy
        ld = bpy.data.lights.new('BakeWindow', 'AREA')
        ld.shape, ld.size, ld.size_y = 'RECTANGLE', w, h
        ld.energy = radiance * math.pi * w * h
        ld.color = WINDOW_COLOR
        ld.cycles.is_portal = False
        lo = bpy.data.objects.new('BakeWindow_' + o.name[16:24], ld)
        rot = o.matrix_world.to_quaternion()
        lo.matrix_world = Matrix.Translation(o.matrix_world.translation + rot @ __import__('mathutils').Vector((0, 0, -WINDOW_OFFSET))) @ rot.to_matrix().to_4x4()
        scene.collection.objects.link(lo)
        n += 1
    return n


def lamp_override(obj):
    """Surface = Emission(lamp_mask) so EMIT bakes only the ceiling-lamp glow."""
    undo = []
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        tree = mat.node_tree
        out = next((n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
        if out is None:
            continue
        if not out.inputs['Surface'].is_linked:
            continue
        old = out.inputs['Surface'].links[0].from_socket
        sock = lambda ss, ident: next(s for s in ss if s.identifier == ident)
        attr = tree.nodes.new('ShaderNodeAttribute'); attr.attribute_name = 'lamp_mask'
        mul = tree.nodes.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'
        sock(mul.inputs, 'Factor_Float').default_value = 1.0
        sock(mul.inputs, 'B_Color').default_value = (*LAMP_COLOR, 1.0)
        tree.links.new(attr.outputs['Fac'], sock(mul.inputs, 'A_Color'))
        em = tree.nodes.new('ShaderNodeEmission')
        tree.links.new(sock(mul.outputs, 'Result_Color'), em.inputs['Color'])
        tree.links.new(em.outputs[0], out.inputs['Surface'])
        undo.append((tree, out, old, [attr, mul, em]))
    return undo


def ao_both_override(obj):
    """Emission R = AO along the normal, G = AO along the flipped normal: both sides'
    contact AO in ONE EMIT pass (was two AO bakes, front + flipped)."""
    undo = []
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        tree = mat.node_tree
        out = next((n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
        if out is None or not out.inputs['Surface'].is_linked:
            continue
        old = out.inputs['Surface'].links[0].from_socket
        geo = tree.nodes.new('ShaderNodeNewGeometry')
        neg = tree.nodes.new('ShaderNodeVectorMath'); neg.operation = 'SCALE'; neg.inputs['Scale'].default_value = -1.0
        a1 = tree.nodes.new('ShaderNodeAmbientOcclusion'); a2 = tree.nodes.new('ShaderNodeAmbientOcclusion')
        for a in (a1, a2):
            a.only_local = False; a.samples = 16; a.inputs['Distance'].default_value = AO_DISTANCE
        cc = tree.nodes.new('ShaderNodeCombineColor'); em = tree.nodes.new('ShaderNodeEmission')
        L = tree.links.new
        L(geo.outputs['Normal'], neg.inputs[0]); L(geo.outputs['Normal'], a1.inputs['Normal'])
        L(neg.outputs[0], a2.inputs['Normal'])
        L(a1.outputs['AO'], cc.inputs[0]); L(a2.outputs['AO'], cc.inputs[1])
        L(cc.outputs[0], em.inputs['Color']); L(em.outputs[0], out.inputs['Surface'])
        undo.append((tree, out, old, [geo, neg, a1, a2, cc, em]))
    return undo


def diffuse_override(obj):
    """Surface = white Diffuse BSDF (undo list in emission_override format)."""
    undo = []
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        tree = mat.node_tree
        out = next((n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
        if out is None or not out.inputs['Surface'].is_linked:
            continue
        old = out.inputs['Surface'].links[0].from_socket
        d = tree.nodes.new('ShaderNodeBsdfDiffuse')
        d.inputs['Color'].default_value = (1, 1, 1, 1)
        made = [d]
        # Keep the material's cut-outs: an opaque white surface turned alpha-holed covers
        # (picture frame front over the print, kitchen frames) into a wall, so the print
        # behind baked black. Opacity follows the engine: AP 0 = hole, AP >= 0.8 opaque.
        src = _opacity_source(tree)
        if src is not None:
            ramp = tree.nodes.new('ShaderNodeMapRange')
            ramp.inputs['From Min'].default_value = 0.0
            ramp.inputs['From Max'].default_value = 0.8
            ramp.clamp = True
            if isinstance(src, float):
                ramp.inputs['Value'].default_value = src
            else:
                tree.links.new(src, ramp.inputs['Value'])
            tr = tree.nodes.new('ShaderNodeBsdfTransparent')
            mix = tree.nodes.new('ShaderNodeMixShader')
            tree.links.new(ramp.outputs['Result'], mix.inputs['Fac'])
            tree.links.new(tr.outputs[0], mix.inputs[1])
            tree.links.new(d.outputs[0], mix.inputs[2])
            tree.links.new(mix.outputs[0], out.inputs['Surface'])
            made += [ramp, tr, mix]
        else:
            tree.links.new(d.outputs[0], out.inputs['Surface'])
        undo.append((tree, out, old, made))
    return undo


def _opacity_source(tree):
    """Socket (or constant) feeding the material's opacity, None when fully opaque."""
    for n in tree.nodes:
        if n.type == 'GROUP' and n.node_tree and 'AP' in n.inputs:
            s = n.inputs['AP']
            if s.is_linked:
                return s.links[0].from_socket
            return float(s.default_value) if float(s.default_value) < 0.999 else None
    for n in tree.nodes:
        if n.type == 'BSDF_PRINCIPLED':
            s = n.inputs['Alpha']
            if s.is_linked:
                return s.links[0].from_socket
            return float(s.default_value) if float(s.default_value) < 0.999 else None
    return None


def mark_lamps(o, lights):
    """Ceiling fixtures: a piece hanging above 1.2 m whose footprint holds one of the
    scene's ceiling area lights (main_light*). Its down-facing faces get lamp_mask=1."""
    if not lights or not len(o.data.polygons):
        return False
    import mathutils
    co = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    lo, hi = co.min(0), co.max(0)
    size = hi - lo
    # hangs above 1.2 m, and is fixture sized (< 2 m across, < 1.2 m tall):
    # curtains and wall panels also reach the ceiling lights' footprint.
    if lo[2] < 12.0 or max(size[0], size[1]) > 20.0 or size[2] > 12.0:
        return False
    hit = any(lo[0] - 1 <= p.x <= hi[0] + 1 and lo[1] - 1 <= p.y <= hi[1] + 1 and p.z >= hi[2] - 20 for p in lights)
    if not hit:
        return False
    nrm = np.empty(len(o.data.polygons) * 3, np.float32)
    o.data.polygons.foreach_get('normal', nrm)
    mask = (nrm.reshape(-1, 3)[:, 2] < -0.3).astype(np.float32)
    att = o.data.attributes.get('lamp_mask') or o.data.attributes.new('lamp_mask', 'FLOAT', 'FACE')
    att.data.foreach_set('value', mask)
    return True


BURIED_REACH = float(os.environ.get('LM_BURIED_REACH', 3.0))   # 30 cm


def _cpus():
    """CPU quota of this container (cgroup cpu.max), else the CPUs this process may run on."""
    try:
        q, period = open('/sys/fs/cgroup/cpu.max').read().split()
        if q != 'max':
            return max(1, int(int(q) / int(period)))
    except (OSError, ValueError):
        pass
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)


# LM_FORK_WORKERS: processes for the per-face ray loops (mark_buried). A BVH ray cast holds the GIL, so threads do
# not help; forked children share the tree and the arrays (copy on write, read only) and each writes its own rows.
FORK_WORKERS = max(1, int(os.environ.get('LM_FORK_WORKERS', '0')) or min(_cpus(), 8))


def fork_rows(n, rows, workers=FORK_WORKERS):
    """rows(lo, hi) -> uint8 array of hi - lo, run for n rows in `workers` forked children (a shared anonymous
    mapping carries the results back). The same rows give the same bytes as rows(0, n) here. A child that fails
    (or a platform without fork) gives None: the caller runs it in this process."""
    import mmap
    if workers < 2 or n < 100_000 or not hasattr(os, 'fork'):
        return None
    sys.stdout.flush(); sys.stderr.flush()
    out = mmap.mmap(-1, n)
    pids, ok = [], True
    try:
        for w in range(workers):
            lo, hi = n * w // workers, n * (w + 1) // workers
            pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    np.frombuffer(out, np.uint8, hi - lo, lo)[:] = rows(lo, hi)
                    code = 0
                finally:
                    os._exit(code)   # no Blender / Python shutdown in the child
            pids.append(pid)
    except OSError as error:   # out of processes / memory: finish what started, then the caller runs it here
        print('FURN_LM fork_rows:', error, flush=True)
        ok = False
    ok = all([os.waitpid(p, 0)[1] == 0 for p in pids]) and ok
    res = None
    if ok:
        view = np.frombuffer(out, np.uint8, n)
        res = view.copy()
        del view
    out.close()
    return res


DUP_TOL = 0.005   # 0.5 mm in 10 cm scene units


# Above this many faces the joined furniture is not loaded into bmesh: a 22 M-face office
# (1p-kTB62TB6DyX4-mV4jFA without the face budget, 2026-11-23) was killed (out of memory) in
# the scene clean-up, bmesh of the whole mesh. Faces are deleted with a geometry-nodes modifier
# instead (keeps every attribute), and the cross-placement coplanar pass is skipped.
BMESH_MAX_FACES = int(os.environ.get('LM_BMESH_MAX_FACES', 8_000_000))


def delete_faces(obj, drop):
    """Delete the faces with these indices (and the edges / vertices left unused)."""
    me = obj.data
    if len(me.polygons) <= BMESH_MAX_FACES:
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in drop], context='FACES')
        bm.to_mesh(me)
        bm.free()
        return
    name = '_eb_drop'
    mask = np.zeros(len(me.polygons), bool)
    mask[drop] = True
    me.attributes.new(name, 'BOOLEAN', 'FACE').data.foreach_set('value', mask)
    del mask
    ng = bpy.data.node_groups.new('_eb_delete_faces', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gi, go = ng.nodes.new('NodeGroupInput'), ng.nodes.new('NodeGroupOutput')
    de = ng.nodes.new('GeometryNodeDeleteGeometry')
    de.domain = 'FACE'
    de.mode = 'ALL'
    na = ng.nodes.new('GeometryNodeInputNamedAttribute')
    na.data_type = 'BOOLEAN'
    na.inputs['Name'].default_value = name
    ng.links.new(gi.outputs[0], de.inputs['Geometry'])
    ng.links.new(na.outputs['Attribute'], de.inputs['Selection'])
    ng.links.new(de.outputs['Geometry'], go.inputs[0])
    mod = obj.modifiers.new('eb_delete_faces', 'NODES')
    mod.node_group = ng
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    if name in obj.data.attributes:
        obj.data.attributes.remove(obj.data.attributes[name])
    bpy.data.node_groups.remove(ng)


def remove_duplicate_faces(obj, coplanar=True, cross_piece_only=False):
    """Delete faces that repeat another face exactly: same centre and area within
    DUP_TOL, same vertex count, normal in the same direction. Uploaded models carry
    such copies (fridge: 7,245 pairs of 23k faces; all furniture: 544k pairs). Each
    copy got its own UV2 texel, so the two shaded differently, z-fought in the web
    view and shadowed each other in the bake. Back-to-back pairs (opposite normals,
    thin double-sided parts) are kept.
    cross_piece_only: the joined scene mesh after the per-model clean-up; only copies
    between DIFFERENT placements (lm_piece) go, so a model's own faces are decided
    once, in the model stage, and never again by rounding in world space."""
    me = obj.data
    n = len(me.polygons)
    cen = np.empty(n * 3, np.float32); me.polygons.foreach_get('center', cen)
    nrm = np.empty(n * 3, np.float32); me.polygons.foreach_get('normal', nrm)
    area = np.empty(n, np.float32); me.polygons.foreach_get('area', area)
    tot = np.empty(n, np.int32); me.polygons.foreach_get('loop_total', tot)
    key = np.concatenate([np.round(cen.reshape(-1, 3) / DUP_TOL),
                          np.round(nrm.reshape(-1, 3) * 4),          # same direction only
                          np.round(np.sqrt(area) / DUP_TOL)[:, None],
                          tot[:, None]], axis=1).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    keep = np.zeros(n, bool); keep[first] = True
    if cross_piece_only and 'lm_piece' in me.attributes:
        pid = np.empty(n, np.int32); me.attributes['lm_piece'].data.foreach_get('value', pid)
        keep = pid[first[inv.ravel()]] == pid      # same piece as its group's first face: kept
        keep[first] = True
    drop = np.flatnonzero(~keep)
    if len(drop):
        delete_faces(obj, drop)
    if cross_piece_only and 'lm_piece' in me.attributes and os.environ.get('LM_CROSS_COPLANAR', '1') == '1':
        return int(len(drop)) + cross_piece_coplanar(obj)
    return int(len(drop)) + (remove_coplanar_overlaps(obj) if coplanar else 0)


def push_regions(bm, pid, pairs):
    """Scene pass: move whole flat panels back so no two overlapping panels share a depth.
    pairs: (back_face, front_face) of coplanar overlaps between placements.
    No split: splitting one triangle off a flat door and moving it opened a crack along the
    triangle edge (a dark diagonal on mesh_38 / archi_7.001); a panel (same placement, same plane,
    connected by shared vertex positions; models split by Edge Split meet only by position) moves
    by moving its vertices, so neighbouring side faces just stretch.
    Layers (2026-11-18): the old rule pushed every 'back' panel by the same 0.5 mm. A panel that was
    the back of one overlap and a neighbour that was the back of ANOTHER overlap both moved 0.5 mm
    and stayed coplanar with each other (upper cabinet archi_7.001 / archi_22.001 0.01 mm apart,
    corner units). Now every panel gets depth = 1 + depth of the panels in front of it (longest path;
    a cycle is broken at the edge whose back panel has the higher placement id) and moves back by
    depth x PUSH_BACK, so every overlapping pair ends at least PUSH_BACK apart."""
    bm.faces.ensure_lookup_table(); bm.verts.ensure_lookup_table()
    vkey = lambda v: (round(v.co.x / 1e-3), round(v.co.y / 1e-3), round(v.co.z / 1e-3))
    seeds = {f for pr in pairs for f in pr}
    at_pos = {}
    cand_p = {int(pid[s]) for s in seeds}
    for f in bm.faces:
        if int(pid[f.index]) in cand_p:
            for v in f.verts:
                at_pos.setdefault(vkey(v), []).append(f)
    panel = {}                                   # face -> panel id
    members = []
    for s in seeds:
        if s in panel:
            continue
        k = len(members); members.append([s]); panel[s] = k
        f0 = bm.faces[s]; n0 = f0.normal.copy(); c0 = f0.verts[0].co.copy()
        stack = [f0]
        while stack:
            f = stack.pop()
            for v in f.verts:
                for g in at_pos.get(vkey(v), ()):
                    if g.index in panel or pid[g.index] != pid[s]:
                        continue
                    if g.normal.dot(n0) < 0.999 or abs((g.verts[0].co - c0).dot(n0)) > COPLANAR_TOL:
                        continue
                    panel[g.index] = k; members[k].append(g.index); stack.append(g)
    front_of = {}                                # back panel -> set of panels in front of it
    for b, f in pairs:
        pb, pf = panel[b], panel[f]
        if pb != pf:
            front_of.setdefault(pb, set()).add(pf)
    ppid = [int(pid[m[0]]) for m in members]
    depth = {}
    state = {}
    def dep(p):                                  # iterative longest path, cycle-safe
        stack = [(p, iter(sorted(front_of.get(p, ()))))]
        state[p] = 1
        best = {p: 0}
        while stack:
            q, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                stack.pop(); state[q] = 2; depth[q] = best[q]
                if stack:
                    par = stack[-1][0]; best[par] = max(best[par], depth[q] + 1)
                continue
            if state.get(nxt) == 2:
                best[q] = max(best[q], depth[nxt] + 1)
            elif state.get(nxt) == 1:            # cycle: keep the edge only if q has the higher placement id
                if ppid[q] > ppid[nxt]:
                    best[q] = max(best[q], 1)
            else:
                state[nxt] = 1; best[nxt] = 0; stack.append((nxt, iter(sorted(front_of.get(nxt, ())))))
    for p in range(len(members)):
        if p not in depth:
            dep(p)
    vmove = {}
    moved = 0
    for p, fs in enumerate(members):
        if depth.get(p, 0) <= 0:
            continue
        moved += len(fs)
        for i in fs:
            for v in bm.faces[i].verts:
                if v.index not in vmove or vmove[v.index][0] < depth[p]:
                    vmove[v.index] = (depth[p], bm.faces[i].normal.copy())
    for vi, (k, n) in vmove.items():
        bm.verts[vi].co -= n.normalized() * (PUSH_BACK * k)
    report['coplanar_pushed'] = moved
    report['coplanar_layers'] = max(depth.values()) if depth else 0
    return moved


def faces_near_other_piece(co, lv, ls_, pid):
    """Faces whose box (+1 mm) overlaps the box (+1 mm) of a face of another placement.
    Every point the coplanar test probes lies on the tested face, and a face it can hit is within
    1 mm of that point, so their boxes overlap: a face outside this set cannot have a hit.
    Small faces go through a 5 cm voxel grid (a voxel under the boxes of two placements marks
    both); the few big ones (floor / ceiling panels across the office) are compared box to box."""
    n = len(ls_)
    fmin = np.minimum.reduceat(co[lv], ls_, axis=0) - COPLANAR_TOL
    fmax = np.maximum.reduceat(co[lv], ls_, axis=0) + COPLANAR_TOL
    lo = np.floor(fmin / NEAR_VOXEL).astype(np.int64)
    hi = np.floor(fmax / NEAR_VOXEL).astype(np.int64)
    span = hi - lo + 1
    count = span.prod(1)
    big = count > NEAR_BIG_VOXELS
    near = np.zeros(n, bool)
    small = np.flatnonzero(~big)
    if len(small):
        c = count[small]
        face = np.repeat(small, c)
        off = np.arange(len(face)) - np.repeat(np.cumsum(c) - c, c)
        base = lo[small].min(0)
        dims = hi[small].max(0) - base + 1
        sx, sy = span[face, 0], span[face, 1]
        key = ((lo[face, 2] - base[2] + off // (sx * sy)) * dims[1]
               + lo[face, 1] - base[1] + (off // sx) % sy) * dims[0] + lo[face, 0] - base[0] + off % sx
        del off, sx, sy
        npid = int(pid.max()) + 1
        voxel_piece = np.unique(key * npid + pid[face])
        voxels, pieces_in = np.unique(voxel_piece // npid, return_counts=True)
        near[face[np.isin(key, voxels[pieces_in >= 2])]] = True
        del key, face, voxel_piece
    extent = fmax - fmin
    order = []
    for axis in range(3):
        o = np.argsort(fmin[:, axis], kind='stable')
        order.append((o, fmin[o, axis], float(extent[:, axis].max())))
    for j in np.flatnonzero(big):
        axis = int(np.argmin(extent[j]))     # thin axis of the panel: a narrow sorted window
        o, s, reach = order[axis]
        idx = o[np.searchsorted(s, fmin[j, axis] - reach):np.searchsorted(s, fmax[j, axis], 'right')]
        hit = np.all((fmin[idx] <= fmax[j]) & (fmax[idx] >= fmin[j]), 1) & (pid[idx] != pid[j])
        if hit.any():
            near[idx[hit]] = True
            near[j] = True
    return near


def cross_piece_coplanar(obj):
    """Coplanar overlaps BETWEEN placements (kitchen: upper / lower cabinet sides, worktop and
    carcass tops of neighbouring units). The per-model clean-up never sees them and the scene
    step had dropped only exact copies, so they z-fought on the web. Only faces whose centre
    lies inside another placement's box (+1 mm) are tested, against faces of other placements.
    That box filter alone kept 99.9 % of an office's 5.04 M faces (2026-11-23: one placement's box
    spans the whole floor) and the test took 285 s; faces_near_other_piece first keeps the 24 %
    that can touch another placement at all, so the same faces are tested as before."""
    me = obj.data
    n = len(me.polygons)
    if n > BMESH_MAX_FACES:
        print('FURN_LM cross-piece coplanar: skipped,', n, 'faces >', BMESH_MAX_FACES,
              '(bmesh of the whole mesh does not fit in memory)', flush=True)
        return 0
    t0 = time.perf_counter()
    pid = np.empty(n, np.int32); me.attributes['lm_piece'].data.foreach_get('value', pid)
    cen = np.empty(n * 3, np.float32); me.polygons.foreach_get('center', cen); cen = cen.reshape(-1, 3)
    nv = len(me.vertices)
    co = np.empty(nv * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    ls_ = np.empty(n, np.int64); me.polygons.foreach_get('loop_start', ls_)
    lt_ = np.empty(n, np.int64); me.polygons.foreach_get('loop_total', lt_)
    lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', lv)
    near = np.flatnonzero(faces_near_other_piece(co, lv, ls_, pid))
    # placement boxes as before: vertices of no face count for placement 0
    vpid = np.zeros(nv, np.int32); vpid[lv] = np.repeat(pid, lt_)
    vo = np.argsort(vpid, kind='stable')
    pieces, first = np.unique(vpid[vo], return_index=True)
    lo = np.minimum.reduceat(co[vo], first, axis=0) - COPLANAR_TOL
    hi = np.maximum.reduceat(co[vo], first, axis=0) + COPLANAR_TOL
    c, p_ = cen[near], pid[near]
    inside = np.zeros(len(near), bool)
    face_pieces = set(np.unique(pid).tolist())
    # x-sorted centres: each placement box looks only at the centres in its x range
    xo = np.argsort(c[:, 0], kind='stable')
    xs = c[xo, 0]
    for k, p in enumerate(pieces):
        if int(p) not in face_pieces:
            continue
        idx = xo[np.searchsorted(xs, lo[k, 0], 'left'):np.searchsorted(xs, hi[k, 0], 'right')]
        hit = np.all((c[idx, 1:] >= lo[k, 1:]) & (c[idx, 1:] <= hi[k, 1:]), 1) & (p_[idx] != p)
        inside[idx[hit]] = True
    cand = near[inside]
    t_filter = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    k = remove_coplanar_overlaps(obj, only=cand.tolist(), pid=pid)
    print('FURN_LM cross-piece coplanar: near', len(near), 'candidates', len(cand), 'of', n,
          'filter', t_filter, 's test', round(time.perf_counter() - t0, 1), 's', flush=True)
    return k


COPLANAR_TOL = 0.01   # 1 mm in 10 cm scene units
NEAR_VOXEL = 0.5      # 5 cm voxels of faces_near_other_piece
NEAR_BIG_VOXELS = 4096  # faces over more voxels than this are compared box to box
PUSH_BACK = 0.005     # 0.5 mm: rear layer of a partial coplanar overlap
# One-pass two-sided bake: a flipped copy (FLIP_GAP behind the surface, UV2 moved
# B_ROWS UDIM rows up) is joined to the bake target, so light / shadow / AO of both
# sides come out of ONE bake call each (9 passes -> 5). Measured slower (run17: 5 passes
# 550 s vs 9 passes 489 s; doubled faces and texels make each pass ~100 s), so off by
# default. LM_ONEPASS=1 turns it on.
ONEPASS = os.environ.get('LM_ONEPASS', '0') == '1'
FLIP_GAP = 0.002      # 0.2 mm
B_ROWS = 2


def add_flipped_copy(obj):
    me = obj.data.copy()
    me.flip_normals()
    me.update()
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', co)
    vn = np.empty(n * 3, np.float32); me.vertices.foreach_get('normal', vn)
    me.vertices.foreach_set('co', co + vn * FLIP_GAP)    # along the flipped normal
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers[UV].data.foreach_get('uv', uv)
    uv[1::2] += B_ROWS
    me.uv_layers[UV].data.foreach_set('uv', uv)
    me.update()
    dup = bpy.data.objects.new(obj.name + '_B', me)
    dup.matrix_world = obj.matrix_world
    for col in obj.users_collection:
        col.objects.link(dup)
    bpy.ops.object.select_all(action='DESELECT')
    dup.select_set(True)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.join()


def split_flipped_tiles(prefix, name):
    """Tiles of the flipped copy (tile + 10 * B_ROWS) -> <prefix>_<name>_b.<tile>.exr."""
    for p in OUT.glob(f'{prefix}_{name}.*.exr'):
        t = int(p.stem.split('.')[-1])
        if t >= 1001 + 10 * B_ROWS:
            if name == 'mask':
                continue                    # unused; left in place (the blend save packs it)
            p.replace(OUT / f'{prefix}_{name}_b.{t - 10 * B_ROWS}.exr')


def remove_coplanar_overlaps(obj, only=None, pid=None):
    """Exact copies were not all of it: the fridge still z-fought. Its doors carry a
    second, differently triangulated skin in the same plane (other face shapes, so the
    exact-copy test missed it). A face is dropped when another face lies within 1 mm of
    its centre, faces the same way and is larger (equal area: the later index goes).
    The kept face covers it, so nothing visible is lost.
    only / pid (joined scene mesh): test only the faces in `only` and compare them only with
    faces of another placement (pid = lm_piece per face), e.g. a lower cabinet's top under
    the worktop of the next unit."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from bmesh.geometry import intersect_face_point
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm)
    n = len(bm.faces)
    cen = np.empty(n * 3, np.float32); me.polygons.foreach_get('center', cen); cen = cen.reshape(-1, 3)
    nrm = np.empty(n * 3, np.float32); me.polygons.foreach_get('normal', nrm); nrm = nrm.reshape(-1, 3)
    area = np.empty(n, np.float32); me.polygons.foreach_get('area', area)
    drop = []
    push = set()
    pairs = []                                    # scene pass: (back face, front face)
    near = tree.find_nearest_range
    todo = range(n)
    if os.environ.get('LM_COPLANAR_FAST', '0') == '1':
        # Tested 2026-11-16: 2.6 M of 3.8 M faces stayed candidates (Edge Split leaves the
        # models in many loose pieces), 368 s vs 492 s, but it missed 14 % of the drops and
        # 19 % of the pushes (grid edges). Off by default.
        # Pre-filter (the per-face BVH loop over 3.8 M faces took ~380 s): an overlap needs
        # another face in (about) the same plane that is NOT edge-connected to this one
        # (a flat triangulated top is one connected sheet; a second skin is separate).
        # Faces are bucketed by (normal, plane offset) on two shifted grids; only faces
        # whose bucket holds 2+ connected components go through the exact test.
        sys.path.insert(0, HERE)
        from orient_parts import _components
        ls_ = np.empty(n, np.int64); me.polygons.foreach_get('loop_start', ls_)
        lt_ = np.empty(n, np.int64); me.polygons.foreach_get('loop_total', lt_)
        lv = np.empty(len(me.loops), np.int64); me.loops.foreach_get('vertex_index', lv)
        vlab = _components(len(me.vertices), np.repeat(lv[ls_], lt_), lv)
        comp = vlab[lv[ls_]]
        dpl = (nrm * cen).sum(1)
        cand = np.zeros(n, bool)
        for sh in (0.0, 0.5):
            kn = np.floor(nrm * 6 + sh).astype(np.int64) + 8
            kd = np.floor(dpl / COPLANAR_TOL + sh).astype(np.int64)
            key = ((kn[:, 0] * 17 + kn[:, 1]) * 17 + kn[:, 2]) * (1 << 40) + (kd - kd.min())
            o = np.lexsort((comp, key))
            ks, cs = key[o], comp[o]
            start = np.r_[True, ks[1:] != ks[:-1]]
            gid = np.cumsum(start) - 1
            newc = np.r_[True, (ks[1:] != ks[:-1]) | (cs[1:] != cs[:-1])]
            ncomp = np.bincount(gid, newc.astype(np.int64))
            cand[o] |= ncomp[gid] >= 2
        todo = np.flatnonzero(cand).tolist()
        print('FURN_LM coplanar candidates', len(todo), 'of', n, flush=True)
    if only is not None:
        todo = list(only)
    for i in todo:
        c = Vector(cen[i])
        ni = Vector(nrm[i])
        dropped = False
        for loc, _, j, _ in near(c, COPLANAR_TOL):
            if j == i or float(nrm[i] @ nrm[j]) < 0.99 or (pid is not None and pid[j] == pid[i]):
                continue
            # the centre must project INTO face j: a neighbour in the same plane only
            # touches it at an edge (in-plane offset > 0), so tiny cloth triangles survive
            off = c - loc
            inplane = off - Vector(nrm[j]) * off.dot(Vector(nrm[j]))
            if inplane.length > 1e-5:
                continue
            if area[j] > area[i] * 1.0001 or (abs(area[j] - area[i]) <= area[i] * 1e-4 and j < i):
                # Face i goes only when face j covers ALL of it: centre-only coverage
                # deleted kitchen door / cabinet triangles that face j covered just in
                # part, leaving holes (black wall seen through the upper cabinet).
                fj = bm.faces[j]
                nj = Vector(nrm[j])
                ok = True
                for lv in bm.faces[i].verts:
                    q = lv.co + (c - lv.co) * 0.02            # 2 % inward: edge precision
                    if abs((q - fj.verts[0].co).dot(nj)) > COPLANAR_TOL or not intersect_face_point(fj, q):
                        ok = False
                        break
                if not ok:
                    continue
                drop.append(i)
                dropped = True
                break
        if dropped:
            continue
        # Partial overlap (lower cabinet: door skins of two materials 0.01 mm apart,
        # triangulated differently, so neither covers the other): no face can go, but
        # the rear one is pushed back PUSH_BACK below. A depth buffer cannot separate
        # 0.01 mm at 10 m (z-fighting stripes); 0.5 mm it can. Centre plus three inward
        # points find overlaps whose centre lies outside the other face.
        for q in [c] + [v.co + (c - v.co) * 0.25 for v in bm.faces[i].verts]:
            hit = False
            for loc, _, j, _ in near(q, COPLANAR_TOL):
                if j == i or float(nrm[i] @ nrm[j]) < 0.99 or (pid is not None and pid[j] == pid[i]):
                    continue
                off = q - loc
                if (off - Vector(nrm[j]) * off.dot(Vector(nrm[j]))).length > 1e-5:
                    continue
                d = (loc - q).dot(ni)                         # > 0: face j is in front
                if pid is not None:
                    # scene pass: one rule per placement pair, so a whole skin moves together.
                    # Rear face goes back; exactly coplanar (|d| <= 1 um): the higher placement id
                    # goes back. Face j may not be a candidate itself (centre outside this
                    # placement's box), so it is pushed from here. The old tie rule (face index)
                    # pushed some triangles of each skin: the door showed front and rear skins
                    # in a diagonal patchwork (mesh_38, archi_7.001).
                    if abs(d) <= 1e-6:
                        back, front = (i, j) if pid[i] > pid[j] else (j, i)
                    else:
                        back, front = (i, j) if d > 0 else (j, i)
                    push.add(back); pairs.append((back, front))
                    hit = True
                    break
                if d > 1e-6 or (abs(d) <= 1e-6 and j < i):
                    push.add(i)
                    hit = True
                    break
            if hit:
                break
    push -= set(drop)
    drop_f = [bm.faces[i] for i in drop]          # refs before split() changes the table
    if push and pid is not None:
        dropped_set = set(drop)
        push_regions(bm, pid, [(b_, f_) for b_, f_ in pairs if b_ not in dropped_set and f_ not in dropped_set])
        print('FURN_LM coplanar dropped', len(drop), 'overlap pairs', len(pairs), '-> panel faces moved', report['coplanar_pushed'],
              'layers', report['coplanar_layers'], flush=True)
        if drop_f:
            bmesh.ops.delete(bm, geom=drop_f, context='FACES')
        bm.to_mesh(me)
        bm.free()
        return len(drop)
    if push:
        pf = [bm.faces[i] for i in push]
        out = bmesh.ops.split(bm, geom=pf, use_only_faces=False)
        geom = out.get('geom_out', out.get('geom'))
        if geom is None:
            raise RuntimeError(f'bmesh.ops.split returned {list(out)}')
        vmap = {}
        for f in (g for g in geom if isinstance(g, bmesh.types.BMFace)):
            for v in f.verts:
                vmap.setdefault(v, Vector()).__isub__(f.normal)
        for v, s in vmap.items():
            if s.length > 0:
                v.co += s.normalized() * PUSH_BACK
    report['coplanar_pushed'] = len(push)
    print('FURN_LM coplanar dropped', len(drop), 'pushed', len(push), flush=True)
    if drop_f:
        bmesh.ops.delete(bm, geom=drop_f, context='FACES')
    if drop or push:
        bm.to_mesh(me)
    bm.free()
    return len(drop)


def mark_buried(obj):
    """Face attribute lm_buried = 1 where the face sits inside another piece.

    Test: a ray from the face along its normal meets a BACK face within 30 cm, i.e.
    the face looks at the inside of a closed shell (bed pillows pushed into the
    headboard). Such faces are never seen but bake black and bled onto the visible
    pillow next to them; the web export treats their texels as empty.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    me = obj.data
    if len(me.polygons) > BMESH_MAX_FACES:
        # no bmesh copy of a huge mesh (see BMESH_MAX_FACES); only the hit normal is used here
        tree = BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())
    else:
        bm = bmesh.new()
        bm.from_mesh(me)
        tree = BVHTree.FromBMesh(bm)
        bm.free()
    n = len(me.polygons)
    cen = np.empty(n * 3, np.float32); me.polygons.foreach_get('center', cen)
    nrm = np.empty(n * 3, np.float32); me.polygons.foreach_get('normal', nrm)
    cen, nrm = cen.reshape(-1, 3), nrm.reshape(-1, 3)
    org = cen + nrm * 0.002
    cast = tree.ray_cast

    def rows(lo, hi):
        f = np.zeros(hi - lo, np.uint8)
        for i in range(lo, hi):
            d = Vector(nrm[i])
            hit = cast(Vector(org[i]), d, BURIED_REACH)
            if hit[2] is not None and hit[1].dot(d) > 0:
                f[i - lo] = 1
        return f
    # one ray per face: 13.8 M rays took 118 s on BDCG in one process
    got = fork_rows(n, rows)
    flag = (got if got is not None else rows(0, n)).astype(np.float32)
    att = me.attributes.get('lm_buried') or me.attributes.new('lm_buried', 'FLOAT', 'FACE')
    att.data.foreach_set('value', flag)
    return int(flag.sum())


def orient_open_side(obj, scene):
    """Reverse faces whose front points into something and whose back is open.

    Replaces the flipped-normal second bake (3 extra passes, max of two sides taken in
    post): a bake shades the normal side only, so a face wound into the floor, a wall
    or another piece (rug underside, mirrored parts) baked its blocked side. Test per
    face: one ray along +normal and one along -normal, BURIED_REACH long, against the
    furniture and the visible space. Flip only when the front is hit and the back is
    open. Faces open on both sides (curtains, thin sheets) or closed on both keep
    their winding.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    verts, faces = [], []
    for o in [obj] + [o for o in scene.objects if o.type == 'MESH' and o is not obj and not o.hide_render
                      and not any(k in o.name for k in ('edge_filter', 'side-filter', 'Node'))]:
        me = o.data
        co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        if o is not obj:
            m = np.array(o.matrix_world, np.float32)
            co = co @ m[:3, :3].T + m[:3, 3]
        base = len(verts)
        verts += [Vector(v) for v in co]
        faces += [[base + i for i in p.vertices] for p in me.polygons]
    tree = BVHTree.FromPolygons(verts, faces)
    del verts, faces
    me = obj.data
    n = len(me.polygons)
    cen = np.empty(n * 3, np.float32); me.polygons.foreach_get('center', cen)
    nrm = np.empty(n * 3, np.float32); me.polygons.foreach_get('normal', nrm)
    cen, nrm = cen.reshape(-1, 3), nrm.reshape(-1, 3)
    flip = np.zeros(n, bool)
    cast = tree.ray_cast
    for i in range(n):
        d = Vector(nrm[i])
        c = Vector(cen[i])
        f = cast(c + d * 0.002, d, BURIED_REACH)[3]
        if f is None:
            continue
        # Flip only when the back is open. 'Back hit farther than front' also flipped the
        # underside of every closed shell (cushion bottom 1 cm over the floor, top 5 cm
        # away inside): 25-60% of faces turned inward and baked black.
        flip[i] = cast(c - d * 0.002, -d, BURIED_REACH)[3] is None
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in np.flatnonzero(flip)])
    bm.to_mesh(me)
    bm.free()
    kept = me.attributes.get(CORNER_NORMAL_ATTR)
    if kept is not None and flip.any():
        # a reversed face shades its new front: its kept corner normals turn with it (corners stay in face order)
        lt = np.empty(n, np.int64); me.polygons.foreach_get('loop_total', lt)
        sel = np.repeat(flip, lt)
        cn = np.empty(len(me.loops) * 3, np.float32); kept.data.foreach_get('vector', cn); cn = cn.reshape(-1, 3)
        cn[sel] *= -1
        kept.data.foreach_set('vector', cn.ravel())
        del cn, sel
    att = me.attributes.get('lm_oriented') or me.attributes.new('lm_oriented', 'BOOLEAN', 'FACE')
    att.data.foreach_set('value', flip.tolist())
    return int(flip.sum())


# GPU compositor needs an EGL/OpenGL context: headless WSL Blender crashed on it
# (EGL_BAD_MATCH, exit 139). CPU stays the default; GPU only where a GL context exists.
DENOISE_DEVICE = os.environ.get('LM_DENOISE_DEVICE', 'CPU')


def denoise_images(imgs):
    """SimpleBake's compositor denoise (same appended scene, per UDIM tile), with the
    compositor on the GPU, and the denoise scene appended once per run."""
    if os.environ.get("LM_DENOISE_ASYNC", "1") == "1":   # CPU worker, overlaps the next bake
        import async_denoise
        return async_denoise.submit(imgs)
    s = bpy.data.scenes.get('compositor_denoise')
    if s is None:
        import SimpleBake
        path = os.path.dirname(SimpleBake.__file__) + '/resources/denoise.blend/Scene/'
        bpy.ops.wm.append(filename='compositor_denoise', directory=path)
        s = bpy.data.scenes['compositor_denoise']
        try:
            s.render.compositor_device = DENOISE_DEVICE
        except (AttributeError, TypeError) as e:
            print('FURN_LM denoise device not set:', e, flush=True)
        report['denoise_device'] = getattr(s.render, 'compositor_device', None)
        # LM_DENOISE_QUALITY=FAST was measured slower here (15 s vs 11 s per pass, run16),
        # so the default stays HIGH.
        q = os.environ.get('LM_DENOISE_QUALITY', 'HIGH')
        for n in s.compositing_node_group.nodes:
            if n.type == 'DENOISE' and hasattr(n, 'quality'):
                try:
                    n.quality = q
                except TypeError as e:
                    print('FURN_LM denoise quality not set:', e, flush=True)
        report['denoise_quality'] = q
    i_node = next(n for n in s.compositing_node_group.nodes if n.label == 'image')
    for img in imgs:
        s.render.resolution_x, s.render.resolution_y = img.size[0], img.size[1]
        s.render.image_settings.file_format = img.file_format
        s.render.image_settings.color_depth = img['SB_bit_depth']
        s.render.image_settings.color_mode = img['SB_channels']
        s.render.image_settings.exr_codec = img['SB_exr_codec']
        s.view_settings.view_transform = 'Standard'
        ext = bpy.path.abspath(img.filepath)
        for t in [t.number for t in img.tiles]:
            p = ext.replace('<UDIM>', str(t))
            tile = bpy.data.images.load(p)
            i_node.image = tile
            bpy.ops.render.render(use_viewport=False, scene=s.name)
            os.remove(p)
            bpy.data.images['Render Result'].save_render(p, scene=s)
            bpy.data.images.remove(tile)
        img.reload()
        img['SB_denoised'] = True


def bake():
    bpy.ops.wm.open_mainfile(filepath=str(WORK / f'furn_unwrap{SUFFIX}.blend'))
    scene = bpy.data.scenes['Scene']
    hi = bpy.data.objects.get('Furniture_High')
    if HIGH and hi is not None and 'lm_oriented' not in hi.data.attributes:
        # older unwrap without the winding pass: needs FORCE_UNWRAP=1 (two-sided bake gone)
        raise RuntimeError('furn_unwrap_high.blend predates orient_open_side: rerun with FORCE_UNWRAP=1')
    if HIGH and hi is not None and 'lm_buried' not in hi.data.attributes:
        # computed once per unwrap and stored in it (geometry unchanged, glb stays valid)
        report['buried_faces'] = mark_buried(hi)
        bpy.ops.wm.save_as_mainfile(filepath=str(WORK / f'furn_unwrap{SUFFIX}.blend'))
        tick('buried', buried_faces=report['buried_faces'])
    gpu(scene)
    scene.cycles.samples = SAMPLES
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.time_limit = TIME_LIMIT
    scene.world.light_settings.distance = AO_DISTANCE   # same reach as the space
    world_sun_sampling(scene)
    report['sun_gain'] = boost_sun(scene)
    report['world_gain'] = boost_world(scene)
    import bake_quality as bq
    bq.apply(scene, report)
    report['window_lights'] = add_window_lights(scene)
    for o in scene.objects:
        if o.type == 'MESH' and not o.hide_render and ('edge_filter' in o.name or 'side-filter' in o.name
                                                       or 'Node' in o.name):
            o.hide_render = True
    sys.path.insert(0, sb_parent)
    addon_utils.enable('SimpleBake', default_set=True, persistent=False)
    sb = bpy.context.preferences.addons['SimpleBake'].preferences
    sb.no_update_check = True
    sb.saveonbake = False
    sbp = scene.SimpleBake_Props
    sbp.global_mode = 'CyclesBake'
    sbp.cyclesbake_cs = 'Non-Color'
    for prop in sbp.bl_rna.properties:
        if prop.identifier.startswith('selected_') and prop.type == 'BOOLEAN':
            setattr(sbp, prop.identifier, False)
    sbp.cycles_s2a = False
    sbp.tex_per_mat = False
    sbp.merged_bake = False
    sbp.new_uv_option = False
    sbp.prefer_existing_sbmap = True
    sbp.auto_detect_udims = True
    sbp.everything32bitfloat = True
    sbp.everything_16bit = False
    sbp.copy_and_apply = False
    sbp.preserve_materials = True
    sbp.save_bakes_external = True
    sbp.export_path = str(OUT)
    sbp.export_folder_per_object = False
    sbp.save_obj_external = False
    sbp.export_file_format = 'OPEN_EXR'
    sbp.keep_internal_after_export = True
    sbp.rundenoise = False
    sbp.do_aa = False
    sbp.isolate_objects = False
    sbp.bgbake_temp_dir = str(WORK / 'sb_temp')
    from SimpleBake.bake_operators.common_bake_support import common_prestart
    if os.environ.get('LM_SAVE_PREBAKE'):
        # bake-ready scene for a manual test bake (sun x7, world x2, window lights, quality
        # settings, filters hidden, SimpleBake set up); nothing baked yet
        bpy.ops.wm.save_as_mainfile(filepath=os.environ['LM_SAVE_PREBAKE'], copy=True)
        tick('prebake_saved', path=os.environ['LM_SAVE_PREBAKE'])
        if os.environ.get('LM_PREBAKE_ONLY') == '1':
            return                     # the Combined path bakes from the saved file
    lit = {'use_pass_direct': True, 'use_pass_indirect': True, 'use_pass_color': False}
    col = {'use_pass_direct': False, 'use_pass_indirect': False, 'use_pass_color': True}
    for obj_name, (prefix, tile) in OBJECTS.items():
        obj = bpy.data.objects.get(obj_name)
        if obj is None:
            continue
        if ONEPASS and obj_name == 'Furniture_High':
            add_flipped_copy(obj)
            tick('flipped_copy', faces=len(obj.data.polygons))
        sbp.imgwidth = sbp.imgheight = sbp.outputwidth = sbp.outputheight = tile
        sbp.cp_list.clear()
        sbp.objects_list.clear()
        item = sbp.objects_list.add()
        item.name = obj.name
        item.obj_point = obj
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        # AO passes: many samples, no denoise (the denoiser smeared AO into blotches).
        passes = [('light', 'DIFFUSE', lit, True, None, False), ('shadow', 'AO', {}, False, None, False),
                  ('light_b', 'DIFFUSE', lit, True, None, True), ('shadow_b', 'AO', {}, False, None, True),
                  ('albedo', 'DIFFUSE', col, False, None, False), ('emit', 'EMIT', {}, False, None, False),
                  ('lamp', 'EMIT', {}, False, 'lamp', False)]
        if obj_name == 'Furniture_Special':
            passes += [('alpha', 'EMIT', {}, False, 'engine', False), ('rome', 'EMIT', {}, False, 'rome', False)]
        if obj_name == 'Furniture_High':
            # high keeps the uploaded materials; only light, shadow and ONE mask pass
            # (R = engine opacity, G = ceiling-lamp mask) are baked on UV2. Every bake
            # call re-syncs the whole scene into Cycles (~15 s even at 1 sample), so
            # the mask shares one pass instead of two.
            # shadow = light visibility (SHADOW), ao = short contact AO; both denoised.
            # Flipped (_b) passes are back: the per-face orient_open_side() guess left
            # 86-97% of the faces it turned black (bed, piano, counter) and missed the
            # down-wound kitchen top. Both sides are baked; the web export keeps the lit one.
            # shadow = direct / direct with Furniture_High casting no shadow (see space_lm:
            # the SHADOW bake counted every house light, lit cabinets read 0.1 and the two
            # triangles of one door came out 0.10 vs 0.18, visible as dark triangles).
            direct = {'use_pass_direct': True, 'use_pass_indirect': False, 'use_pass_color': False}
            # Order groups the passes by scene state (front / no-shadow / flipped) so the
            # mesh is flipped once each way, and persistent data can keep the Cycles scene.
            passes = [('light', 'DIFFUSE', lit, True, None, False), ('shadow', 'DIFFUSE', direct, True, None, False),
                      ('ao', 'AO', {}, True, None, False),
                      ('shadowns', 'DIFFUSE', direct, True, 'noshadow', False),
                      ('shadowns_b', 'DIFFUSE', direct, True, 'noshadow', True),
                      ('light_b', 'DIFFUSE', lit, True, None, True), ('shadow_b', 'DIFFUSE', direct, True, None, True),
                      ('ao_b', 'AO', {}, True, None, True),
                      ('mask', 'EMIT', {}, False, 'engine', False)]
            scene.render.use_persistent_data = os.environ.get('LM_PERSISTENT', '0') == '1'
            if os.environ.get('LM_MERGE_AO', '1') == '1':
                # contact AO of both sides in one EMIT pass (R front, G flipped): 9 -> 8 passes
                passes = [p for p in passes if p[0] not in ('ao', 'ao_b')]
                passes.insert(3, ('aoboth', 'EMIT', {}, True, 'aoboth', False))
            if ONEPASS:
                passes = [p for p in passes if not p[5]]
        only = os.environ.get('LM_ONLY_PASSES')
        if only:                                   # timing tests: a subset of passes
            passes = [p for p in passes if p[0] in only.split(',')]
        for name, kind, flags, denoise, override, flipped in passes:
            sb.img_name_format = f'{prefix}_{name}'
            scene.cycles.bake_type = kind
            scene.cycles.samples = {'AO': AO_SAMPLES, 'SHADOW': SHADOW_SAMPLES}.get(kind, SAMPLES)
            if name in ('aoboth', 'ao', 'ao_b'):
                scene.cycles.samples = AO_SAMPLES
            elif name.startswith('shadow'):
                scene.cycles.samples = SHADOW_SAMPLES
            scene.cycles.samples = bq.spp(name, scene.cycles.samples)
            denoise = denoise and bq.denoise_on(name)
            for key, value in flags.items():
                setattr(scene.render.bake, key, value)
            scene.render.bake.margin = BAKE_MARGIN
            scene.render.bake.margin_type = 'ADJACENT_FACES'
            if flipped:
                obj.data.flip_normals()
            if override == 'noshadow':
                obj.visible_shadow = False
            if override == 'engine':
                restore_group = engine_opacity_override()
                # Non-GLTF_NODE materials (plain Principled) still go through the AP route.
                undo = emission_override(obj, 'alpha', skip_engine=True)
            else:
                restore_group = None
                if override == 'lamp':
                    undo = lamp_override(obj)
                elif override == 'aoboth':
                    undo = ao_both_override(obj)
                elif kind in ('DIFFUSE', 'AO', 'SHADOW') and name != 'albedo':
                    # Lightmap = irradiance: bake the target with a plain white diffuse
                    # surface. Glossy / glass engine materials have ~no diffuse lobe,
                    # so their light and shadow sheets came out black (side table).
                    undo = diffuse_override(obj)
                else:
                    undo = emission_override(obj, override) if override else []
            try:
                tp = time.perf_counter()
                if os.environ.get('LM_NATIVE', '0') == '1':
                    import native_bake
                    imgs, res = native_bake.bake(obj, kind, f'{prefix}_{name}', str(OUT), tile, UV)
                else:
                    if not common_prestart(bpy.context):
                        raise RuntimeError('SimpleBake preflight failed')
                    before = set(bpy.data.images.keys())
                    res = bpy.ops.simplebake.bake_operation_cyclesbake()
                    imgs = [i for i in bpy.data.images if i.name not in before and i.get('SB_bake_operation_id')]
                report.setdefault('bake_sec', {})[name] = round(time.perf_counter() - tp, 1)
                if imgs and denoise:
                    td = time.perf_counter()
                    denoise_images(imgs)
                    report.setdefault('denoise_sec', {})[name] = round(time.perf_counter() - td, 1)
            finally:
                undo_override(undo)
                if restore_group:
                    restore_group()
                if flipped:
                    obj.data.flip_normals()
                if override == 'noshadow':
                    obj.visible_shadow = True
            if ONEPASS and obj_name == 'Furniture_High':
                split_flipped_tiles(prefix, name)
            tick(f'bake_{prefix}_{name}', **{f'{prefix}_{name}': list(res)})
    if os.environ.get("LM_DENOISE_ASYNC", "1") == "1":
        import async_denoise
        report['denoise_wait_sec'] = async_denoise.wait_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(WORK / f'furn_baked{SUFFIX}.blend'))
    tick('saved', exported=sorted(p.name for p in OUT.glob('furn*.exr')))


unwrap() if stage == 'unwrap' else bake()
