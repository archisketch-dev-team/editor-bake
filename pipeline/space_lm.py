"""Space lightmap per the user's recipe (stage 'unwrap' or 'bake').

unwrap: roofs, floors, walls and finish surfaces -> join -> new UV -> merge 0.001
        -> Smart UV Project -> UVPackmaster Tiles (8 x 1, rotation step 45)
bake  : SimpleBake CyclesBake on that UV, 4K per UDIM tile, 32bit float,
        compositor denoise, export. Two passes: light (diffuse direct+indirect,
        no colour) and shadow (AO).
Run: blender -b --python space_lm.py -- <stage> <in.blend> <work_dir> <out_dir> <simplebake_parent>
The input .blend is only read; results are written to work_dir/out_dir.
"""
import json
import sys
import time
from pathlib import Path

import addon_utils
import bpy

stage, src, work, out, sb_parent = sys.argv[sys.argv.index('--') + 1:]
WORK, OUT = Path(work), Path(out)
WORK.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
import os
TILE = int(os.environ.get('LM_TILE', 1024))   # lightmaps vary slowly: 1K per UDIM tile is enough
TILES_X = 8
FLOOR_TILES = int(os.environ.get('LM_FLOOR_TILES', 3))   # floor-only tiles out of TILES_X
PAD_PX = int(os.environ.get('LM_PAD_PX', 16))             # island padding, texels
# LM_SPACE_PACKER=glim: the UDIM tiles are packed by GLIM's packer (pipeline/glim_tile_pack.py, libglim_pack.so) and the
# UVPackmaster add-on is not loaded. Default uvpm = UVPackmaster pack.tiles as before (rollback: unset it).
SPACE_PACKER = os.environ.get('LM_SPACE_PACKER', 'uvpm')
# GLIM gap / tile-edge distance in texels. UVPackmaster at pixel_margin 16 measured 13 px between islands and 8 px at the
# tile edge (same raster check, eb-uv25 space); GLIM with gap 12 measures 13 and with edge 8 measures 8.
if SPACE_PACKER == 'glim':      # 이 두 설정은 GLIM 패커에서만 읽는다(UVPackmaster 경로는 비어 있거나 잘못된 값에 영향받지 않는다). 빈 값 = 기본값
    GLIM_GAP_PX = int(os.environ.get('LM_SPACE_GAP_PX') or max(2, PAD_PX - 4))
    GLIM_EDGE_PX = int(os.environ.get('LM_SPACE_EDGE_PX') or PAD_PX // 2)
SAMPLES = int(os.environ.get('LM_SAMPLES', 12))  # sweep 12/16/24/32/128: cleaned sheet noise within ~5 %
# Cycles honours time_limit while baking (measured: 4096 samples stop at the limit);
# it caps sampling only, the scene sync / save / denoise of each pass come on top.
TIME_LIMIT = float(os.environ.get('LM_TIME_LIMIT', 10))
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ceiling_ties  # noqa: E402
UV = 'SimpleBake'  # SimpleBake bakes onto a UV map with this name
CEILING = 'bake_ceiling'  # face attribute: 0 = other, 1 = flat roof, 2 = edited ceiling
CONSTRUCTION_FINISHES = ('molecule-', 'tile-')
SPACE_PARTS = ('roof', 'floor', 'edge', 'scheme', *CONSTRUCTION_FINISHES)
t0 = time.perf_counter()
report_path = OUT / f'report_{stage}.json'
report = {'stage': stage, 'timings': {}}


def tick(name, **extra):
    report['timings'][name] = round(time.perf_counter() - t0, 1)
    report.update(extra)
    report_path.write_text(json.dumps(report, indent=1, default=str))
    print('SPACE_LM', name, report['timings'][name], flush=True)


def gpu(scene):
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'CUDA'  # local OptiX fails on this driver (error 7804)
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == 'CUDA'
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'GPU'


def is_floor_part(obj):
    return obj.name.startswith('floor_') or (obj.name.startswith('scheme') and obj.get('type') == 'floor')


def ceiling_kind(obj):
    if obj.name.startswith('roof-'):
        return 2
    return int(obj.name.startswith('roof') or (obj.name.startswith('scheme') and obj.get('type') == 'ceiling'))


def orient_into_rooms(parts):
    """Make every single-sided plane face into its room; a bake shades the normal side.

    floor_<room> faces up, roof_<room> faces down, edge_<room>_n (walls) face the
    side that stands over the floor of the same room. The structures are under a
    mirrored parent (scale -0.015), so world normals are taken from the world
    vertex positions, not from the stored local normals.
    """
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    floors = []
    for o in parts:
        if is_floor_part(o):
            verts = [o.matrix_world @ v.co for v in o.data.vertices]
            floors.append(BVHTree.FromPolygons(verts, [p.vertices[:] for p in o.data.polygons]))
    all_verts, all_faces = [], []
    for o in parts:
        # Finish overlays sit close to the base walls and would look like the opposite wall face.
        if o.name.startswith(('scheme', *CONSTRUCTION_FINISHES)):
            continue
        base = len(all_verts)
        all_verts += [o.matrix_world @ v.co for v in o.data.vertices]
        all_faces += [[base + i for i in p.vertices] for p in o.data.polygons]
    everything = BVHTree.FromPolygons(all_verts, all_faces)
    by_name = {o.name: o for o in parts}
    twin_centre = {}
    for o in parts:
        if o.name.startswith('edge_') and o.name[-2:] in ('_0', '_1'):
            twin = by_name.get(o.name[:-1] + ('1' if o.name.endswith('0') else '0'))
            if twin is not None and len(twin.data.vertices):
                pts = [twin.matrix_world @ v.co for v in twin.data.vertices]
                twin_centre[o.name] = sum(pts, Vector()) / len(pts)
    stats = {'floor': 0, 'roof': 0, 'wall': 0, 'wall_unknown': 0, 'faces': 0}
    for o in parts:
        ceiling = ceiling_kind(o)
        # Edited ceilings and construction finishes already define their own front faces.
        if ceiling == 2 or o.name.startswith(CONSTRUCTION_FINISHES):
            continue
        floor = is_floor_part(o)
        mw = o.matrix_world
        bm = bmesh.new()
        bm.from_mesh(o.data)
        flip = []
        for f in bm.faces:
            pts = [mw @ v.co for v in f.verts]
            n = (pts[1] - pts[0]).cross(pts[2] - pts[0])
            for i in range(3, len(pts)):
                n += (pts[i - 1] - pts[0]).cross(pts[i] - pts[0])
            if n.length == 0:
                continue
            n.normalize()
            c = sum(pts, Vector()) / len(pts)
            stats['faces'] += 1
            if floor:
                if n.z < 0:
                    flip.append(f); stats['floor'] += 1
            elif ceiling:
                if n.z > 0:
                    flip.append(f); stats['roof'] += 1
            else:
                h = Vector((n.x, n.y, 0))
                if h.length < 1e-6:
                    continue
                h.normalize()
                # The side facing the wall's own thickness meets the opposite
                # wall face within 40 cm; the room side does not.
                front = everything.ray_cast(c + h * .01, h, 4.0)[0] is not None
                back = everything.ray_cast(c - h * .01, -h, 4.0)[0] is not None
                if front == back and o.name in twin_centre:
                    # edge_<wall>_0 / _1 are the two faces of one wall: the room
                    # side is the one facing away from the twin face.
                    away = (c - twin_centre[o.name])
                    away.z = 0
                    if away.length > 1e-6:
                        front, back = h.dot(away) < 0, h.dot(away) > 0
                if front == back:
                    # Fall back to: which side stands over a floor (0.5 m out).
                    def over_floor(side):
                        q = c + side * h * 5.0
                        return any(t.ray_cast(Vector((q.x, q.y, 1000.0)), Vector((0, 0, -1)), 5000.0)[0] is not None
                                   for t in floors)
                    front, back = not over_floor(1), not over_floor(-1)
                if front and not back:
                    flip.append(f); stats['wall'] += 1
                elif front == back:
                    stats['wall_unknown'] += 1
        if flip:
            bmesh.ops.reverse_faces(bm, faces=flip)
            bm.to_mesh(o.data)
        bm.free()
    return stats


def orient_closed_constructions(parts):
    """Turn closed construction solids (a column built from molecule- panels) outward; a bake shades the normal side.

    orient_into_rooms leaves construction finishes as they come, and a column's panels can come facing its inside:
    an office scene (2026-12-10): both wooden columns near one wall baked black on every side (old and GLIM bakes alike)
    because each of their faces looked into the column. Panels that touch each other (corners within CLOSE_GAP)
    form a shell; in a shell that closes a volume (|signed volume| over half its box) every face that looks into
    the solid is reversed. Open panels (a wall finish, a floor tile) enclose nothing and stay as they are.
    LM_ORIENT_CONSTRUCTIONS=0 skips this.
    """
    if os.environ.get('LM_ORIENT_CONSTRUCTIONS', '1') != '1':
        return {'skipped': True}
    import bmesh
    from mathutils import Vector, kdtree
    from mathutils.bvhtree import BVHTree
    CLOSE_GAP = 0.5                                   # scene units (10 cm): 5 cm
    objs = [o for o in parts if o.name.startswith(CONSTRUCTION_FINISHES) and len(o.data.polygons)]
    stats = {'objects': len(objs), 'shells': 0, 'closed': 0, 'reversed_shells': 0, 'reversed_faces': 0}
    if not objs:
        return stats
    verts, owner = [], []                             # world vertex, object index
    for k, o in enumerate(objs):
        mw = o.matrix_world
        for v in o.data.vertices:
            verts.append(mw @ v.co); owner.append(k)
    tree = kdtree.KDTree(len(verts))
    for i, v in enumerate(verts):
        tree.insert(v, i)
    tree.balance()
    parent = list(range(len(objs)))

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, v in enumerate(verts):
        for _co, j, _d in tree.find_range(v, CLOSE_GAP):
            a, b = root(owner[i]), root(owner[j])
            if a != b:
                parent[b] = a
    shells = {}
    for k in range(len(objs)):
        shells.setdefault(root(k), []).append(k)
    stats['shells'] = len(shells)
    for members in shells.values():
        pts = [np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in (objs[k] for k in members)]
        allp = np.concatenate(pts)
        c = allp.mean(0)
        vol = 0.0
        for k, P in zip(members, pts):
            for p in objs[k].data.polygons:
                q = P[list(p.vertices)] - c
                for t in range(1, len(q) - 1):
                    vol += float(np.dot(q[0], np.cross(q[t], q[t + 1]))) / 6
        ext = allp.max(0) - allp.min(0)
        box = float(ext[0] * ext[1] * ext[2])
        if box <= 0 or abs(vol) < 0.5 * box:
            continue
        stats['closed'] += 1
        # Per face, as the panels of one column can disagree (its top faced out, its sides in): a ray from the face
        # along its normal leaves a closed shell after an even number of the shell's faces, so an odd count means
        # the face looks into the solid.
        sv, sf = [], []
        for k, P in zip(members, pts):
            for p in objs[k].data.polygons:
                sf.append([len(sv) + i for i in range(len(p.vertices))])
                sv += [Vector(P[i]) for i in p.vertices]
        shell = BVHTree.FromPolygons(sv, sf)
        flipped = 0
        for k, P in zip(members, pts):
            o = objs[k]
            bm = bmesh.new()
            bm.from_mesh(o.data)
            mw = o.matrix_world
            flip = []
            for f in bm.faces:
                wp = [mw @ v.co for v in f.verts]
                n = (wp[1] - wp[0]).cross(wp[2] - wp[0])
                for i in range(3, len(wp)):
                    n += (wp[i - 1] - wp[0]).cross(wp[i] - wp[0])
                if n.length == 0:
                    continue
                n.normalize()
                o_ = sum(wp, Vector()) / len(wp) + n * 1e-3
                hits = 0
                while hits < 64:
                    loc = shell.ray_cast(o_, n)[0]
                    if loc is None:
                        break
                    hits += 1
                    o_ = loc + n * 1e-3
                if hits % 2:
                    flip.append(f)
            if flip:
                bmesh.ops.reverse_faces(bm, faces=flip)
                bm.to_mesh(o.data)
                flipped += len(flip)
            bm.free()
        if flipped:
            stats['reversed_shells'] += 1
            stats['reversed_faces'] += flipped
    return stats


def _pack_glim_group(space, group, count):
    """Pack the faces flagged in `group` (bool per polygon) into `count` tiles from tile 0 with GLIM's packer (object mode).
    Islands keep their relative scale, may turn by 90 degrees and never touch a tile border. Raises when no layout fits."""
    import glim_tile_pack
    me = space.data
    me.calc_loop_triangles()
    nl, nt = len(me.loops), len(me.loop_triangles)
    tri = np.empty(nt * 3, np.int64); me.loop_triangles.foreach_get('loops', tri)
    tpoly = np.empty(nt, np.int64); me.loop_triangles.foreach_get('polygon_index', tpoly)
    tri = tri.reshape(-1, 3)[np.asarray(group)[tpoly]]
    if not len(tri):
        return {'glim': 'empty group'}
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co)
    lv = np.empty(nl, np.int64); me.loops.foreach_get('vertex_index', lv)
    uv = np.empty(nl * 2, np.float32); me.uv_layers[UV].data.foreach_get('uv', uv)
    out, info = glim_tile_pack.pack_tiles(co.reshape(-1, 3)[lv], uv.reshape(-1, 2), tri, count, TILE,
                                          GLIM_GAP_PX, GLIM_EDGE_PX)
    me.uv_layers[UV].data.foreach_set('uv', out.ravel())
    me.update()
    return {'glim': info}


def unwrap():
    bpy.ops.wm.open_mainfile(filepath=src)
    scene = bpy.data.scenes['Scene']
    tick('open')
    parts = [o for o in scene.objects
             if o.type == 'MESH' and not o.hide_render
             and o.name.startswith(SPACE_PARTS)
             and 'Node' not in o.name and 'edge_filter' not in o.name]
    report['source'] = {'objects': len(parts), 'faces': sum(len(o.data.polygons) for o in parts)}
    if bpy.context.object and bpy.context.object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    for o in parts:
        if o.data.users > 1:
            o.data = o.data.copy()
        # Keep the source type after joining. Ceiling-editor areas, moldings and
        # light troughs have the roof- prefix, including their vertical faces.
        ceiling = o.data.attributes.new(CEILING, 'INT', 'FACE')
        kind = ceiling_kind(o)
        ceiling.data.foreach_set('value', np.full(len(o.data.polygons), kind, dtype=np.int32))
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    # Drop the mirrored parent (scale -0.015) into the mesh, so face winding is
    # the normal the bake shades from.
    bpy.ops.object.parent_clear(type='CLEAR_KEEP_TRANSFORM')
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    report['flipped_faces'] = orient_into_rooms(parts)
    report['closed_constructions'] = orient_closed_constructions(parts)
    print('SPACE_LM closed_constructions', report['closed_constructions'], flush=True)
    # Ceilings in one plane over the same area shade each other black in the bake (see ceiling_ties).
    report['ceiling_ties'] = ceiling_ties.separate(parts, ceiling_kind)
    print('SPACE_LM ceiling_ties', report['ceiling_ties'], flush=True)
    bpy.ops.object.select_all(action='DESELECT')
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    space = bpy.context.view_layer.objects.active
    space.name = 'Space_Lightmap'
    # The render engine's zfighting_solver Solidify adds a back shell that shares
    # the UVs; baked, the shell overwrites the room-facing texels (walls went black).
    report['removed_modifiers'] = [m.type for m in space.modifiers]
    space.modifiers.clear()
    # Tiling UV0 stays the render UV; the new map is only for the lightmap.
    tiling = space.data.uv_layers[0]
    tiling.active_render = True
    for extra in [l for l in space.data.uv_layers if l != tiling]:
        space.data.uv_layers.remove(extra)
    lm = space.data.uv_layers.new(name=UV)
    space.data.uv_layers.active = lm
    tiling.active_render = True
    v0 = len(space.data.vertices)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=0.001)
    bpy.ops.object.mode_set(mode='OBJECT')
    # Zero-area faces (collapsed by the merge or modelled flat) still get a UV island from
    # Smart UV / UVPackmaster, and that island landed on top of a real wall (kitchen: a
    # 0-area roof face at 3.45 m shared texels with the wall next to the upper cabinet,
    # baked last and painted a black triangle). They are never seen: delete them.
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(space.data)
    flat = [f for f in bm.faces if f.calc_area() < 1e-4]   # < 1 cm2 (scene unit 10 cm)
    bmesh.ops.delete(bm, geom=flat, context='FACES')
    bm.to_mesh(space.data)
    bm.free()
    report['merge'] = {'vertices_before': v0, 'vertices_after': len(space.data.vertices),
                       'zero_area_faces_removed': len(flat)}
    tick('join_merge')
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=1.15192, island_margin=0.0, scale_to_bounds=False)
    tick('smart_uv')
    if SPACE_PACKER != 'glim':
        addon_utils.enable('uvpackmaster4', default_set=False)
        from uvpackmaster4.app_iface import get_main_props
        main = get_main_props(bpy.context)
        main.rotation_enable = True
        main.rotation_step = 45
        main.tile_target_props.mode = '0'  # Tile Grid
        main.tile_target_props.tile_count_y = 1
        # Padding in texels on the 1K tile (was a 0.003 UV fraction = 3 px).
        main.pixel_margin_enable = True
        main.pixel_margin = PAD_PX
        main.pixel_margin_tex_size = 1024
    # Floor gets its own UDIM tiles: on one shared atlas the big wall / ceiling
    # areas took the texels the contact shadows under furniture need.
    bpy.ops.object.mode_set(mode='OBJECT')
    nz = np.empty(len(space.data.polygons) * 3, np.float32)
    space.data.polygons.foreach_get('normal', nz)
    ceiling = np.empty(len(space.data.polygons), np.int32)
    space.data.attributes[CEILING].data.foreach_get('value', ceiling)
    is_floor = (nz.reshape(-1, 3)[:, 2] > 0.9) & (ceiling == 0)
    result = []
    # Each group is packed from tile 1001 (UVPM's start_tile_x was ignored here),
    # then the floor loops are moved right past the wall / ceiling tiles.
    other_tiles = TILES_X - FLOOR_TILES
    for want_floor, count in ((False, other_tiles), (True, FLOOR_TILES)):
        if SPACE_PACKER == 'glim':
            result.append(_pack_glim_group(space, is_floor == want_floor, count))
            continue
        space.data.polygons.foreach_set('select', (is_floor == want_floor).tolist())
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.context.scene.tool_settings.use_uv_select_sync = False
        bpy.ops.uv.select_all(action='SELECT')
        main.tile_target_props.start_tile_x = 0
        main.tile_target_props.tile_count_x = count
        result += list(bpy.ops.uvpackmaster4.pack('EXEC_DEFAULT', mode_id='pack.tiles', pack_op_type='0'))
        bpy.ops.object.mode_set(mode='OBJECT')
    starts = np.empty(len(space.data.polygons), np.int64); space.data.polygons.foreach_get('loop_start', starts)
    totals = np.empty(len(space.data.polygons), np.int64); space.data.polygons.foreach_get('loop_total', totals)
    loop_floor = np.repeat(is_floor, totals)
    luv = np.empty(len(space.data.loops) * 2, np.float32)
    space.data.uv_layers[UV].data.foreach_get('uv', luv)
    luv = luv.reshape(-1, 2)
    luv[loop_floor, 0] += other_tiles
    space.data.uv_layers[UV].data.foreach_set('uv', luv.ravel())
    wu, fu = luv[~loop_floor, 0], luv[loop_floor, 0]
    report['floor_split'] = {'floor_faces': int(is_floor.sum()), 'floor_tiles': FLOOR_TILES,
                             'other_tiles': other_tiles,
                             'other_u': [round(float(wu.min()), 3), round(float(wu.max()), 3)],
                             'floor_u': [round(float(fu.min()), 3), round(float(fu.max()), 3)]}
    if wu.max() > other_tiles or fu.min() < other_tiles:
        raise RuntimeError(f"floor / wall tiles overlap: {report['floor_split']}")
    # Which UDIM tiles got islands, and the UV fill per tile.
    uv = np.empty(len(space.data.loops) * 2, dtype=np.float32)
    space.data.uv_layers[UV].data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    tiles = sorted({1001 + int(np.floor(u)) + 10 * int(np.floor(v)) for u, v in uv})
    tick('glim_pack' if SPACE_PACKER == 'glim' else 'uvpm_pack', uvpm_result=list(result), udim_tiles=tiles,
         uv_range=[uv.min(0).tolist(), uv.max(0).tolist()])
    bpy.ops.wm.save_as_mainfile(filepath=str(WORK / 'space_unwrap.blend'))
    bpy.data.libraries.write(str(OUT / 'space_unwrap_object.blend'), {space}, fake_user=True)
    tick('saved')


# AO is now contact-only (short reach); the broad, light-direction shadow comes from
# its own SHADOW bake of the scene lights. Both denoised (user: post-process = denoise).
AO_DISTANCE = float(os.environ.get('LM_AO_DISTANCE', 1.0))   # 10 units = 1 m: 10 cm reach
AO_SAMPLES = int(os.environ.get('LM_AO_SAMPLES', 12))  # sweep 12/16/24/32/128: cleaned sheet noise within ~5 %
SHADOW_SAMPLES = int(os.environ.get('LM_SHADOW_SAMPLES', 12))  # sweep 12/16/24/32/128: cleaned sheet noise within ~5 %
BAKE_MARGIN = 16
EDGE_RADIUS = float(os.environ.get('LM_EDGE_RADIUS', 0.15))  # 1.5 cm bevel
MERGE_AO_EDGE = os.environ.get('LM_MERGE_AO_EDGE', '1') == '1'
# LM_NATIVE=1: Blender's own bake instead of SimpleBake (native_bake.py), same files
NATIVE = os.environ.get('LM_NATIVE', '0') == '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import native_bake  # noqa: E402


def world_sun_sampling(scene):
    """The scene's sun is a 2-degree disc inside the world shader (ENVIRONMENT >
    RE_IndependentSun), not a Sun lamp (that one is hidden, energy ~0). With the
    automatic world map such a small disc is rarely sampled, so sunlight came out
    as faint noise. A fine manual importance map makes Cycles aim rays at it."""
    w = scene.world
    w.cycles.sampling_method = 'MANUAL'
    w.cycles.sample_map_resolution = 4096
    w.cycles.max_bounces = 1024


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
    """Bake only: world sun disc x SUN_GAIN (same as furn_lm.boost_sun, keep in step)."""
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

    Same as furn_lm.add_window_lights (keep the two in step): portal size and
    direction, WINDOW_OFFSET in front of it, radiance WINDOW_GAIN x the ceiling lights'.
    """
    import math
    from mathutils import Matrix, Vector
    if WINDOW_GAIN <= 0:
        return 0
    ref = []
    for o in scene.objects:
        d = o.data if o.type == 'LIGHT' else None
        if d and d.type == 'AREA' and not d.cycles.is_portal and o.name.startswith('main_light') and not o.hide_render:
            sx, sy, _ = o.matrix_world.to_scale()
            ref.append(d.energy / (math.pi * d.size * sx * (d.size_y if d.shape in ('RECTANGLE', 'ELLIPSE') else d.size) * sy))
    ref.sort()
    radiance = WINDOW_GAIN * (ref[len(ref) // 2] if ref else 0.04)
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
        lo.matrix_world = Matrix.Translation(o.matrix_world.translation + rot @ Vector((0, 0, -WINDOW_OFFSET))) @ rot.to_matrix().to_4x4()
        scene.collection.objects.link(lo)
        n += 1
    return n


def edge_override(obj, with_ao=False):
    """Emission = bevel edge mask, for an EMIT bake. Convex edges only: the mask is
    multiplied by local AO, which is low in concave corners.
    with_ao: one pass for two sheets, R = contact AO (AO node, AO_DISTANCE reach, same
    as the old AO bake), G = edge mask (was two bakes: ao + edge)."""
    undo = []
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        tree = mat.node_tree
        out = next((n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
        if out is None:
            continue
        old = out.inputs['Surface'].links[0].from_socket if out.inputs['Surface'].is_linked else None
        bev = tree.nodes.new('ShaderNodeBevel'); bev.samples = 16; bev.inputs['Radius'].default_value = EDGE_RADIUS
        geo = tree.nodes.new('ShaderNodeNewGeometry')
        dot = tree.nodes.new('ShaderNodeVectorMath'); dot.operation = 'DOT_PRODUCT'
        inv = tree.nodes.new('ShaderNodeMath'); inv.operation = 'SUBTRACT'; inv.inputs[0].default_value = 1.0
        gain = tree.nodes.new('ShaderNodeMath'); gain.operation = 'MULTIPLY'; gain.use_clamp = True
        gain.inputs[1].default_value = 6.0
        ao = tree.nodes.new('ShaderNodeAmbientOcclusion'); ao.only_local = True; ao.samples = 8
        ao.inputs['Distance'].default_value = EDGE_RADIUS * 3
        conv = tree.nodes.new('ShaderNodeMath'); conv.operation = 'MULTIPLY'; conv.use_clamp = True
        conv2 = tree.nodes.new('ShaderNodeMath'); conv2.operation = 'MULTIPLY'; conv2.use_clamp = True
        em = tree.nodes.new('ShaderNodeEmission')
        L = tree.links.new
        L(bev.outputs['Normal'], dot.inputs[0]); L(geo.outputs['Normal'], dot.inputs[1])
        L(dot.outputs['Value'], inv.inputs[1]); L(inv.outputs[0], gain.inputs[0])
        L(gain.outputs[0], conv.inputs[0]); L(ao.outputs['AO'], conv.inputs[1])
        L(conv.outputs[0], conv2.inputs[0]); L(ao.outputs['AO'], conv2.inputs[1])
        made = [bev, geo, dot, inv, gain, ao, conv, conv2, em]
        if with_ao:
            aof = tree.nodes.new('ShaderNodeAmbientOcclusion'); aof.only_local = False; aof.samples = 16
            aof.inputs['Distance'].default_value = AO_DISTANCE
            cc = tree.nodes.new('ShaderNodeCombineColor')
            L(aof.outputs['AO'], cc.inputs[0]); L(conv2.outputs[0], cc.inputs[1])
            L(cc.outputs[0], em.inputs['Color'])
            made += [aof, cc]
        else:
            L(conv2.outputs[0], em.inputs['Color'])
        L(em.outputs[0], out.inputs['Surface'])
        undo.append((tree, out, old, made))

    def restore():
        for tree, out, old, made in undo:
            if old is not None:
                tree.links.new(old, out.inputs['Surface'])
            for n in made:
                tree.nodes.remove(n)
    return restore


# GPU compositor needs an EGL/OpenGL context: headless WSL Blender crashed on it
# (EGL_BAD_MATCH, exit 139). CPU stays the default; GPU only where a GL context exists.
DENOISE_DEVICE = os.environ.get('LM_DENOISE_DEVICE', 'CPU')


def denoise_images(imgs):
    """SimpleBake's compositor denoise (its denoise.blend scene, per UDIM tile), but the
    compositor runs on the GPU and the scene is appended once per run. Same as
    furn_lm.denoise_images (keep the two in step)."""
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
            print('SPACE_LM denoise device not set:', e, flush=True)
        report['denoise_device'] = getattr(s.render, 'compositor_device', None)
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
    bpy.ops.wm.open_mainfile(filepath=str(WORK / 'space_unwrap.blend'))
    scene = bpy.data.scenes['Scene']
    space = bpy.data.objects['Space_Lightmap']
    gpu(scene)
    scene.cycles.samples = SAMPLES
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.time_limit = TIME_LIMIT
    scene.world.light_settings.distance = AO_DISTANCE
    world_sun_sampling(scene)
    report['sun_gain'] = boost_sun(scene)
    report['world_gain'] = boost_world(scene)
    import bake_quality as bq
    bq.apply(scene, report)
    report['window_lights'] = add_window_lights(scene)
    # Filter overlays sit on the wall/edge planes; AO rays from the plane hit
    # them at ~0 distance and come back black in blotches. Keep them out of the bake.
    hidden = []
    for o in scene.objects:
        if o.type == 'MESH' and not o.hide_render and ('edge_filter' in o.name or 'side-filter' in o.name
                                                       or 'Node' in o.name):
            o.hide_render = True
            hidden.append(o.name)
    report['hidden_for_bake'] = len(hidden)
    # Rug fur (RE_SurfaceFur geometry nodes) is a render-only effect; bake the plain mesh.
    fur = 0
    for o in bpy.data.objects:
        for m in o.modifiers:
            if m.type == 'NODES' and 'fur' in m.name.lower():
                m.show_render = m.show_viewport = False
                fur += 1
    report['fur_disabled'] = fur
    sys.path.insert(0, sb_parent)
    addon_utils.enable('SimpleBake', default_set=True, persistent=False)
    sb = bpy.context.preferences.addons['SimpleBake'].preferences
    sb.no_update_check = True
    sb.saveonbake = False
    sb.diffuse_cs = 'sRGB'
    sb.normal_cs = sb.roughness_cs = sb.metal_cs = 'Non-Color'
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
    sbp.imgwidth = sbp.imgheight = sbp.outputwidth = sbp.outputheight = TILE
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
    sbp.rundenoise = False  # run explicitly below, after export
    sbp.do_aa = False
    sbp.isolate_objects = False
    sbp.bgbake_temp_dir = str(WORK / 'sb_temp')
    sbp.cp_list.clear()
    sbp.objects_list.clear()
    item = sbp.objects_list.add()
    item.name = space.name
    item.obj_point = space
    bpy.ops.object.select_all(action='DESELECT')
    space.select_set(True)
    bpy.context.view_layer.objects.active = space
    bpy.ops.wm.save_as_mainfile(filepath=str(WORK / 'space_bake_working.blend'))
    if os.environ.get('LM_PREBAKE_ONLY') == '1':
        tick('prebake_saved', path=str(WORK / 'space_bake_working.blend'))
        return                     # the Combined path bakes from this file (combined_setup.py)
    from SimpleBake.bake_operators.common_bake_support import common_prestart
    # name: (bake type, flags, samples, denoise, override)
    passes = {'light': ('DIFFUSE', {'use_pass_direct': True, 'use_pass_indirect': True, 'use_pass_color': False},
                        SAMPLES, True, None),
              # shadow = direct light / direct light with furniture casting no shadow. The old
              # SHADOW bake gave the visibility of ALL 80 house lights, mostly ones in other
              # rooms behind walls, so lit surfaces read 0.1-0.2 and x3 strength turned them
              # black (kitchen cabinet triangles, wall next to the upper cabinet). The ratio
              # keeps only the shadow the furniture casts (1 = unshadowed).
              'shadow': ('DIFFUSE', {'use_pass_direct': True, 'use_pass_indirect': False, 'use_pass_color': False},
                         SHADOW_SAMPLES, True, None),
              'shadowns': ('DIFFUSE', {'use_pass_direct': True, 'use_pass_indirect': False, 'use_pass_color': False},
                           SHADOW_SAMPLES, True, 'noshadow'),
              # ao = short contact AO only
              'ao': ('AO', {}, AO_SAMPLES, True, None),
              'edge': ('EMIT', {}, 32, False, 'edge')}
    if MERGE_AO_EDGE:
        # one EMIT pass instead of two: R = contact AO (AO node), G = edge mask
        del passes['ao'], passes['edge']
        passes['aoedge'] = ('EMIT', {}, AO_SAMPLES, True, 'aoedge')
    passes = {k: passes[k] for k in bq.only(passes)}
    for name, (kind, flags, samples, denoise, override) in passes.items():
        samples = bq.spp(name, samples)
        denoise = denoise and bq.denoise_on(name)
        sb.img_name_format = f'space_{name}'
        scene.cycles.bake_type = kind
        scene.cycles.samples = samples
        for key, value in flags.items():
            setattr(scene.render.bake, key, value)
        scene.render.bake.margin = BAKE_MARGIN
        scene.render.bake.margin_type = 'ADJACENT_FACES'
        undo = (edge_override(space) if override == 'edge' else
                edge_override(space, with_ao=True) if override == 'aoedge' else None)
        casters = []
        if override == 'noshadow':
            casters = [o for o in scene.objects if o.type == 'MESH' and o is not space and o.visible_shadow]
            for o in casters:
                o.visible_shadow = False
        try:
            if NATIVE:
                imgs, res = native_bake.bake(space, kind, f'space_{name}', str(OUT), TILE, UV)
            else:
                if not common_prestart(bpy.context):
                    raise RuntimeError('SimpleBake preflight failed')
                before = set(bpy.data.images.keys())
                res = bpy.ops.simplebake.bake_operation_cyclesbake()
        finally:
            if undo:
                undo()
            for o in casters:
                o.visible_shadow = True
        if not NATIVE:
            imgs = [i for i in bpy.data.images if i.name not in before and i.get('SB_bake_operation_id')]
        tick('bake_' + name, **{name: {'result': list(res), 'images': [i.name for i in imgs],
                                       'tiles': [t.number for i in imgs for t in i.tiles], 'samples': samples}})
        if imgs and denoise:
            denoise_images(imgs)
            tick('denoise_' + name, denoise_device=report.get('denoise_device'))
    if os.environ.get("LM_DENOISE_ASYNC", "1") == "1":
        import async_denoise
        report['denoise_wait_sec'] = async_denoise.wait_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(WORK / 'space_baked.blend'))
    tick('saved', exported=sorted(p.name for p in OUT.iterdir()))


unwrap() if stage == 'unwrap' else bake()
