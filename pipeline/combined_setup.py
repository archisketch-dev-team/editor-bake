"""White pre-bake blend -> one Combined bake (no separate light / shadow / AO passes).

Adds one UDIM float image per bake object, an Image Texture node (UV 'SimpleBake',
not linked to the shader, active) in each of its materials, and Bake settings, so
Render > Bake in the UI writes the whole lightmap into that image.
Run: blender -b --python combined_setup.py -- <in.blend> <out.blend> <object> <tile_px> [bake_dir]
With bake_dir the bake also runs and the image is saved there as <object>_combined.<UDIM>.exr
(the saved blend stays unbaked).
"""
import contextlib, json, os, sys, time
from pathlib import Path
import bpy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_wait
from bake_progress import report
from orient_probe import atlas_tiles

T_START = time.perf_counter()


def _rss_gb():
    """Resident / peak memory of this Blender process (GB): where a heavy scene peaks."""
    try:
        st = dict(l.split(':', 1) for l in open('/proc/self/status') if l.startswith(('VmRSS', 'VmHWM')))
        return {k: round(int(v.split()[0]) / 1048576, 2) for k, v in st.items()}
    except OSError:
        return {}


def phase_begin(name):
    """Markers for qa/bake_timing.py: the Cycles log lines (--debug-cycles) and the GPU
    monitor samples between BEGIN and END belong to this phase."""
    print('PHASE_BEGIN', name, f'{time.time():.3f}', flush=True)
    print('MEM', name, 'begin', json.dumps(_rss_gb()), flush=True)
    return time.perf_counter()


def phase_end(name, t0, **info):
    print('MEM', name, 'end', json.dumps(_rss_gb()), flush=True)
    print('PHASE_END', name, f'{time.perf_counter() - t0:.2f}', f'{time.time():.3f}', json.dumps(info), flush=True)


args = sys.argv[sys.argv.index('--') + 1:]
src, dst, obj_name, tile_px = args[:4]
tile_px = int(tile_px)
bake_dir = args[4] if len(args) > 4 else None
UV = 'SimpleBake'

_t = phase_begin('open_blend')
bpy.ops.wm.open_mainfile(filepath=src)
phase_end('open_blend', _t)
_t_setup = phase_begin('setup')
scene = bpy.data.scenes['Scene']
bpy.context.window.scene = scene
obj = scene.objects[obj_name]
me = obj.data
if os.environ.get('LM_NO_SOLVER') == '1':
    # the render engine's zfighting_solver (Solidify) off on every object: single-sided faces
    n_off = 0
    for o in bpy.data.objects:
        for m in getattr(o, 'modifiers', []):
            if m.type == 'SOLIDIFY' and 'zfighting' in m.name:
                m.show_render = m.show_viewport = False
                n_off += 1
    print('SOLVER_OFF', n_off, flush=True)

img_name = f'{obj_name}_combined'
old = bpy.data.images.get(img_name)
requested = os.environ.get('LM_TILES', '').split()
# Only the pipeline's saved setup has this marker. Older or user-provided blends scan the UV.
if requested and os.environ.get('LM_PAGE_CHECKPOINT') and old and old.get('atlas_uv') == UV:
    atlas = sorted(tile.number for tile in old.tiles)
else:
    atlas = atlas_tiles(me, UV)
groups = [sorted({int(t) for t in group.split(',')}) for group in requested] or [atlas]
if not all(group and set(group).issubset(atlas) for group in groups):
    raise ValueError(f'LM_TILES {requested} outside atlas {atlas}')
if len(groups) > 1 and (not bake_dir or os.environ.get('LM_NO_SAVE') != '1'
                        or os.environ.get('LM_ALPHA_SHEET') != '0' or os.environ.get('LM_ORIENT') == '1'
                        or os.environ.get('LM_SKIP_COMBINED') == '1'):
    raise ValueError('Multiple tile groups require a prepared page worker')
tiles = groups[0]
if old:
    bpy.data.images.remove(old)


def target_image(numbers, size):
    # Coverage alpha is zero until Cycles writes the texel (including the bake margin).
    image = bpy.data.images.new(img_name, size, size, alpha=True, float_buffer=True, tiled=True)
    image.tiles[0].number = numbers[0]
    for number in numbers[1:]:
        image.tiles.new(tile_number=number)
    for tile in image.tiles:
        image.tiles.active = tile
        with bpy.context.temp_override(edit_image=image):
            bpy.ops.image.tile_fill(color=(0, 0, 0, 0), width=size, height=size, float=True, alpha=True)
    image.file_format = 'OPEN_EXR'
    return image


setup_only = os.environ.get('LM_SKIP_COMBINED') == '1'
progress_stage = 'space' if obj_name == 'Space_Lightmap' else 'furniture'
if bake_dir and not requested:
    report(progress_stage, total=len(atlas), tiles=[])
img = target_image(tiles, 64 if setup_only else tile_px)
if setup_only and not requested:
    img['atlas_uv'] = UV
print('MEM', 'combined_image', len(tiles), json.dumps(_rss_gb()), flush=True)
if os.environ.get('LM_NO_SAVE') != '1':
    blank_dir = os.path.join(os.path.dirname(os.path.abspath(dst)), 'bake_blank')
    os.makedirs(blank_dir, exist_ok=True)
    img.filepath_raw = os.path.join(blank_dir, f'{img_name}.<UDIM>.exr')
    img.save()
    img.pack()
img.filepath_raw = f'//bake/{img_name}.<UDIM>.exr'

# One Image Texture node per material of the bake object, active, unlinked from the shader.
mats = []
for slot in obj.material_slots:
    m = slot.material
    if m is None or not m.use_nodes:
        raise RuntimeError(f'slot without node material on {obj_name}: {slot.name!r}')
    if m in mats:
        continue
    mats.append(m)
    tree = m.node_tree
    for n in [n for n in tree.nodes if n.name in ('BAKE_TARGET', 'BAKE_TARGET_UV')]:
        tree.nodes.remove(n)
    out = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
    uvn = tree.nodes.new('ShaderNodeUVMap')
    uvn.name = uvn.label = 'BAKE_TARGET_UV'
    uvn.uv_map = UV
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.name = tex.label = 'BAKE_TARGET'
    tex.image = img
    tex.interpolation = 'Linear'
    uvn.location = (out.location.x - 500, out.location.y - 350)
    tex.location = (out.location.x - 300, out.location.y - 350)
    tree.links.new(uvn.outputs['UV'], tex.inputs['Vector'])
    for n in tree.nodes:
        n.select = False
    tex.select = True
    tree.nodes.active = tex

me.uv_layers.active = me.uv_layers[UV]  # bake writes through the active UV map

# Combined bake: diffuse + transmission + emission, direct + indirect, no glossy
# (a white rough-0.5 glossy lobe seen along the normal is not part of a lightmap).
scene.render.engine = 'CYCLES'
if os.environ.get('LM_SAMPLES'):
    scene.cycles.samples = int(os.environ['LM_SAMPLES'])
scene.cycles.bake_type = 'COMBINED'
if hasattr(scene.cycles, 'use_guiding'):
    # 'Error preprocessing guiding passes' in the 4096 x 3 tile bake left whole tiles at 0.
    # The render denoiser's guiding passes (albedo / normal) are not needed: the bake is
    # denoised afterwards (gpu_dn_win.py); path guiding is off too.
    scene.cycles.use_guiding = False
    scene.cycles.use_surface_guiding = False
    scene.cycles.use_volume_guiding = False
scene.cycles.use_denoising = False
# The bake stage's render time limit (furn_lm TIME_LIMIT, 10 s) came along in the saved
# scene and cut the 4096 bake short: 40 % of the faces read 0 (salt-and-pepper texels).
scene.cycles.time_limit = 0
scene.cycles.use_adaptive_sampling = False
# Light paths: LM_LIGHT_PATHS=scene (default) keeps what the input blend has; 'lp1' is the
# preset chosen by hand in Blender (2026-11-17), applied whatever the blend holds.
# Caustics on/off stay as in the blend.
LIGHT_PATHS = {
    'lp1': {'max_bounces': 1, 'diffuse_bounces': 1, 'glossy_bounces': 0, 'transmission_bounces': 1,
            'volume_bounces': 0, 'transparent_max_bounces': 8,
            'sample_clamp_direct': 0.0, 'sample_clamp_indirect': 10.0, 'blur_glossy': 0.05},
}
LP_KEYS = list(LIGHT_PATHS['lp1']) + ['caustics_reflective', 'caustics_refractive']
lp_name = os.environ.get('LM_LIGHT_PATHS', 'scene')
LP_BLEND = {k: getattr(scene.cycles, k) for k in LP_KEYS}     # the input blend's own light paths
if lp_name != 'scene':
    if lp_name not in LIGHT_PATHS:
        raise SystemExit(f'LM_LIGHT_PATHS={lp_name}: unknown preset ({", ".join(LIGHT_PATHS)}, scene)')
    for k, v in LIGHT_PATHS[lp_name].items():
        setattr(scene.cycles, k, v)
print('LIGHT_PATHS', lp_name, json.dumps({k: getattr(scene.cycles, k) for k in LP_KEYS}), flush=True)
b = scene.render.bake
b.target = 'IMAGE_TEXTURES'
b.use_selected_to_active = False
b.use_clear = True
b.margin = 16
b.margin_type = 'ADJACENT_FACES'
b.use_pass_direct = b.use_pass_indirect = True
b.use_pass_diffuse = b.use_pass_transmission = b.use_pass_emit = True
b.use_pass_glossy = False

vl = bpy.context.view_layer
for o in scene.objects:
    o.select_set(False)
obj.hide_set(False)
obj.hide_select = False
obj.select_set(True)
vl.objects.active = obj

_DEVICE = {}


def use_gpu():
    """Cycles device from LM_DEVICE: AUTO (OptiX if Cycles lists an OptiX device, else
    CUDA), OPTIX, CUDA or CPU. LM_GPU_IDS='0,1' picks devices of that type by index.
    A requested type with no device is an error, not a silent CPU bake."""
    if _DEVICE:
        return _DEVICE
    prefs = bpy.context.preferences.addons['cycles'].preferences
    want = os.environ.get('LM_DEVICE', 'AUTO').upper()
    avail = {}
    for kind in ('OPTIX', 'CUDA'):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            avail[kind] = []
            continue
        prefs.get_devices()
        avail[kind] = [d.name for d in prefs.devices if d.type == kind]
    kind = ('OPTIX' if avail.get('OPTIX') else 'CUDA') if want == 'AUTO' else want
    if kind == 'CPU':
        scene.cycles.device = 'CPU'
        used = ['CPU']
    else:
        if not avail.get(kind):
            raise SystemExit(f'DEVICE error: {kind} requested, available {avail}')
        prefs.compute_device_type = kind
        prefs.get_devices()
        devs = [d for d in prefs.devices if d.type == kind]
        ids = os.environ.get('LM_GPU_IDS')
        sel = {int(i) for i in ids.split(',')} if ids else set(range(len(devs)))
        for d in prefs.devices:
            d.use = False
        for i, d in enumerate(devs):
            d.use = i in sel
        used = [d.name for d in devs if d.use]
        _DEVICE['ids'] = [d.id for d in devs if d.use]
        if not used:
            raise SystemExit(f'DEVICE error: LM_GPU_IDS={ids} selects none of {[d.name for d in devs]}')
        scene.cycles.device = 'GPU'
    # LM_TEX_LIMIT (e.g. 512): smaller material textures in the bake. Irradiance barely depends on texture
    # detail; a 691-placement office loaded 724 full textures and passed the 18 GB agent memory limit.
    lim = os.environ.get('LM_TEX_LIMIT')
    if lim and lim != 'OFF':
        scene.cycles.texture_limit_render = lim
        scene.render.use_simplify = True
    _DEVICE.update(requested=want, available=avail, type=kind, used=used)
    print('DEVICE', json.dumps(_DEVICE), flush=True)
    return _DEVICE


def bake_device_line(label):
    """The device state Cycles will read, right before a bake call. Waits while another job keeps the GPU busy."""
    if _DEVICE.get('type', 'CPU') != 'CPU':
        gpu_wait.wait_idle(_DEVICE.get('ids', []), label)
    prefs = bpy.context.preferences.addons['cycles'].preferences
    print('BAKE_DEVICE', label, json.dumps({
        'scene_device': scene.cycles.device, 'compute_device_type': prefs.compute_device_type,
        'enabled': [d.name + ' (' + d.type + ')' for d in prefs.devices if d.use],
        'samples': scene.cycles.samples, 'bake_type': scene.cycles.bake_type,
        'adaptive': scene.cycles.use_adaptive_sampling, 'time_limit': scene.cycles.time_limit,
        'denoise': scene.cycles.use_denoising}), flush=True)


# Furniture faces flush with the ceiling (a ceiling panel's top at exactly the ceiling height) share the
# plane with the space's one-sided ceiling: their bake rays hit the ceiling triangles at distance ~0 on some
# texels and miss on others, so the top baked as the ceiling's long fan triangles, light and dark zig-zags
# (BDCGhiICQueJKZLCps-aew '천장' item, seen from above when the viewer hides the ceilings). Those faces are
# lifted CEILING_LIFT above the ceiling in this bake blend only (the web model is exported from the unwrap
# blend), so their rays start clear of it.
CEILING_TOL = float(os.environ.get('LM_CEILING_TOL', 0.02))    # 0.02 unit = 1.3 mm (structures x 0.015 / mm)
CEILING_LIFT = float(os.environ.get('LM_CEILING_LIFT', 0.05))  # 3.3 mm


def lift_ceiling_flush(obj):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    sp = scene.objects.get('Space_Lightmap')
    if sp is None or obj is sp or not len(sp.data.polygons):
        return 0
    sme, smw = sp.data, np.array(sp.matrix_world, np.float64)
    sn = np.empty(len(sme.polygons) * 3, np.float32); sme.polygons.foreach_get('normal', sn)
    sn = sn.reshape(-1, 3) @ np.linalg.inv(smw[:3, :3])                  # normals: inverse transpose
    sn /= np.maximum(np.linalg.norm(sn, axis=1, keepdims=True), 1e-12)
    down = np.flatnonzero(sn[:, 2] < -0.9)
    if not len(down):
        return 0
    sco = np.empty(len(sme.vertices) * 3, np.float32); sme.vertices.foreach_get('co', sco)
    sco = sco.reshape(-1, 3) @ smw[:3, :3].T + smw[:3, 3]
    polys = [sme.polygons[i].vertices[:] for i in down]
    tree = BVHTree.FromPolygons([Vector(v) for v in sco], polys)
    levels = np.unique(np.round([sco[list(pv)][:, 2].mean() for pv in polys], 3))
    fme, fmw = obj.data, np.array(obj.matrix_world, np.float64)
    nf = len(fme.polygons)
    fn = np.empty(nf * 3, np.float32); fme.polygons.foreach_get('normal', fn)
    fn = fn.reshape(-1, 3) @ np.linalg.inv(fmw[:3, :3])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    fc = np.empty(nf * 3, np.float32); fme.polygons.foreach_get('center', fc)
    fc = fc.reshape(-1, 3) @ fmw[:3, :3].T + fmw[:3, 3]
    up = np.flatnonzero(fn[:, 2] > 0.9)
    if not len(up):
        return 0
    near = np.abs(fc[up, 2][:, None] - levels[None, :]).min(1) < CEILING_TOL
    flush = [int(i) for i in up[near] if (h := tree.find_nearest(Vector(fc[i]), CEILING_TOL))[0] is not None]
    if not flush:
        return 0
    ls = np.empty(nf, np.int64); fme.polygons.foreach_get('loop_start', ls)
    lt = np.empty(nf, np.int64); fme.polygons.foreach_get('loop_total', lt)
    lv = np.empty(len(fme.loops), np.int64); fme.loops.foreach_get('vertex_index', lv)
    verts = np.unique(np.concatenate([lv[ls[i]:ls[i] + lt[i]] for i in flush]))
    co = np.empty(len(fme.vertices) * 3, np.float32); fme.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    co[verts] += (np.linalg.inv(fmw[:3, :3]) @ np.array([0.0, 0.0, CEILING_LIFT])).astype(np.float32)
    fme.vertices.foreach_set('co', co.ravel()); fme.update()
    return len(flush)


if obj_name.startswith('Furniture'):
    print('CEILING_FLUSH lifted faces', lift_ceiling_flush(obj), flush=True)
phase_end('setup', _t_setup, materials=len(mats), tiles=tiles, faces=len(me.polygons))
if os.environ.get('LM_ORIENT') == '1':
    # root fix: reverse inside-out regions (cheap two-sided probe), then bake one side only
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import orient_probe
    use_gpu()
    bake_device_line('orient_probe')
    _t = phase_begin('orient_probe')
    # The probe decides which regions are inside out and which are open sheets (both sides
    # baked) by comparing front / back light. With 1 bounce (lp1) the room side of a curtain
    # gets almost no light (the light through the cloth needs a second bounce), so no curtain
    # region passed the sheet test (sheet share 0 % vs 28 % with the blend's light paths) and
    # the curtains were baked on one side only: 26 % of their texels 0, median 0.20 vs 1.30.
    # The decision is about geometry, so the probe always runs with the blend's light paths.
    lp_bake = {k: getattr(scene.cycles, k) for k in LP_KEYS}
    probe_lp = os.environ.get('LM_PROBE_LIGHT_PATHS', 'scene')
    if probe_lp == 'scene':
        for k, v in LP_BLEND.items():
            setattr(scene.cycles, k, v)
    _, oinfo = orient_probe.probe_and_orient(obj, scene, UV, mats, tiles)
    for k, v in lp_bake.items():
        setattr(scene.cycles, k, v)
    oinfo['probe_light_paths'] = probe_lp
    phase_end('orient_probe', _t)
    print('ORIENT', oinfo, flush=True)
    for o in scene.objects:
        o.select_set(False)
    obj.select_set(True)
    vl.objects.active = obj
    me = obj.data
    me.uv_layers.active = me.uv_layers[UV]

_t = phase_begin('save_setup_blend')
if os.environ.get('LM_NO_SAVE') != '1':      # page workers re-bake an already saved setup blend
    bpy.ops.wm.save_as_mainfile(filepath=dst, copy=False)
phase_end('save_setup_blend', _t)
print('SETUP', dst, obj_name, 'materials', len(mats), 'tiles', tiles, 'tile_px', tile_px,
      'samples', scene.cycles.samples, flush=True)

def web_alpha_unresolved(materials):
    """Materials whose opacity the web viewer cannot read from the material itself.
    furn_web.high_material reads AP / Alpha as: a value, an image (through reroutes, a colour
    Mix A input, Separate Color, Normal Map) or one image x constants x colour attributes that are 1 on every face
    of the material (furn_web.alpha_product: nested Math Multiply). The source linked to BAKE_WHITE 'Alpha' is that
    same AP source (white_materials.py). The rule here follows furn_web.alpha_product: with a stricter one a single
    window glass (image x vertex alpha x 0.3, which the web reads) baked the opacity sheet of a whole office
    (300 s, 2026-12-10) and the viewer then read every blend material from it."""
    PASS = {'REROUTE', 'SEPARATE_COLOR', 'SEPRGB', 'SEPARATE_RGB', 'MIX', 'MIX_RGB'}

    def image_source(sock):
        n = sock.links[0].from_node
        hops = 0
        while n.type in PASS and hops < 6:
            ins = [i for i in n.inputs if i.is_linked]
            if not ins:
                break
            n = ins[0].links[0].from_node; hops += 1
        return n.type == 'TEX_IMAGE'

    def product(sock, mat, depth=0):
        """'tex' (one image x constants), 'const' or None (unknown): furn_web.alpha_product"""
        if not sock.is_linked:
            return 'const'
        if depth > 6:
            return None
        if image_source(sock):
            return 'tex'
        link = sock.links[0]
        n = link.from_node
        if n.type == 'ATTRIBUTE' and n.attribute_type == 'GEOMETRY':
            return 'const' if _colour_attr_is_one(mat, n.attribute_name, link.from_socket.name) else None
        if n.type == 'VERTEX_COLOR':
            return 'const' if _colour_attr_is_one(mat, n.layer_name, link.from_socket.name) else None
        if n.type == 'MATH' and n.operation == 'MULTIPLY':
            kinds = [product(i, mat, depth + 1) for i in n.inputs[:2]]
            if None in kinds or kinds.count('tex') > 1:
                return None
            return 'tex' if 'tex' in kinds else 'const'
        return None

    bad = []
    for m in materials:
        gn = m.node_tree.nodes.get('BAKE_WHITE')
        s = gn.inputs['Alpha'] if gn is not None else None
        if s is None or not s.is_linked:
            continue
        if product(s, m) is None:
            bad.append((m.name, s.links[0].from_node.type))
    return bad


def _colour_attr_is_one(mat, attr, out_name):
    """furn_web.vertex_alpha_is_one: colour attribute attr is 1 (alpha, or rgb) on every face that uses mat."""
    meshes = [o.data for o in bpy.data.objects if o.type == 'MESH' and mat.name in o.data.materials]
    if not meshes:
        return False
    for mesh in meshes:
        ca = mesh.color_attributes.get(attr) if attr else mesh.color_attributes.active_color
        if ca is None or ca.domain not in ('CORNER', 'POINT'):
            return False
        slots = [i for i, x in enumerate(mesh.materials) if x is not None and x.name == mat.name]
        n = len(mesh.polygons)
        mi = np.empty(n, np.int32); mesh.polygons.foreach_get('material_index', mi)
        faces = np.isin(mi, slots)
        if not faces.any():
            continue
        px = np.empty(len(ca.data) * 4, np.float32); ca.data.foreach_get('color', px)
        px = px.reshape(-1, 4)
        start = np.empty(n, np.int32); mesh.polygons.foreach_get('loop_start', start)
        total = np.empty(n, np.int32); mesh.polygons.foreach_get('loop_total', total)
        sel_t = total[faces]
        idx = np.repeat(start[faces], sel_t) + (np.arange(int(sel_t.sum())) - np.repeat(np.cumsum(sel_t) - sel_t, sel_t))
        if ca.domain == 'POINT':
            loops = np.empty(len(mesh.loops), np.int32); mesh.loops.foreach_get('vertex_index', loops)
            idx = np.unique(loops[idx])
        ch = px[idx][:, 3] if out_name == 'Alpha' else px[idx][:, :3]
        if ch.size and ch.min() < .999:
            return False
    return True


B_ROWS = 3
_alpha_cache = {}


def _image_alpha_opaque(link):
    """True when an opacity link comes straight (through reroutes) from an image's Alpha output and that image has
    no alpha channel or every alpha value is 1 (a JPEG / RGB PNG, or an RGBA PNG saved fully opaque)."""
    node, socket, hops = link.from_node, link.from_socket, 0
    while node.type == 'REROUTE' and hops < 8:
        if not node.inputs[0].is_linked:
            return False
        lk = node.inputs[0].links[0]
        node, socket, hops = lk.from_node, lk.from_socket, hops + 1
    # CLIP gives alpha 0 outside the image: only the extensions that keep the image's own values count
    if node.type != 'TEX_IMAGE' or socket.name != 'Alpha' or node.image is None or node.extension == 'CLIP':
        return False
    img = node.image
    if img.name not in _alpha_cache:
        opaque = False
        try:
            if img.alpha_mode == 'NONE' or img.channels < 4:
                opaque = True
            elif img.size[0] * img.size[1] > 0:
                px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
                img.pixels.foreach_get(px)
                opaque = bool(px[3::4].min() >= 1.0)
        except Exception:
            opaque = False
        _alpha_cache[img.name] = opaque
    return _alpha_cache[img.name]


def add_back_faces(obj):
    me = obj.data
    # Both sides in ONE bake: a flipped copy of the mesh, FLIP_GAP behind the surface,
    # its UV moved B_ROWS UDIM rows up (furn_lm.add_flipped_copy). The post step keeps
    # the lit side per texel. Only for the bake; the saved blend above stays one-sided.
    # 'sheet': only the open-sheet regions orient_probe marked (curtains, shades).
    # The copy holds only those faces (was me.copy() of the whole mesh plus a bmesh delete, then a join: 3 x a
    # 20 M-face office mesh), and it bakes as a second selected object, as the orient probe does.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import orient_probe
    FLIP_GAP = 0.002
    nf = len(me.polygons)
    if os.environ.get('LM_TWO_SIDED') == 'sheet':
        sh = np.zeros(nf, bool)
        me.attributes['lm_sheet'].data.foreach_get('value', sh)
        sel = np.flatnonzero(sh)
    else:
        sel = np.arange(nf)
    print('BACK_FACES', int(len(sel)), 'of', nf, flush=True)
    for o in scene.objects:
        o.select_set(False)
    obj.select_set(True)
    vl.objects.active = obj
    if not len(sel):
        return
    # flip=True: reversed winding (flip_normals() on a copy with free custom normals would not move them)
    dme = orient_probe._copy(me, sel, UV, obj.name + '_B', back=False, attrs=True, flip=True)
    co = np.empty(len(dme.vertices) * 3, np.float32); dme.vertices.foreach_get('co', co)
    vn = np.empty(len(dme.vertices) * 3, np.float32); dme.vertices.foreach_get('normal', vn)
    dme.vertices.foreach_set('co', co + vn * FLIP_GAP)
    duv = np.empty(len(dme.loops) * 2, np.float32); dme.uv_layers[UV].data.foreach_get('uv', duv)
    duv[1::2] += B_ROWS
    dme.uv_layers[UV].data.foreach_set('uv', duv)
    dme.update()
    dme.uv_layers.active = dme.uv_layers[UV]
    dup = bpy.data.objects.new(obj.name + '_B', dme)
    dup.matrix_world = obj.matrix_world
    for col in obj.users_collection:
        col.objects.link(dup)
    dup.select_set(True)
    me.uv_layers.active = me.uv_layers[UV]
    return dup


def bake_group(img, replace_files):
    bake_device_line('combined')
    t0 = phase_begin('combined_bake')
    bpy.ops.object.bake(type='COMBINED')
    sec = time.perf_counter() - t0
    phase_end('combined_bake', t0)
    t1 = phase_begin('exr_save')
    os.makedirs(bake_dir, exist_ok=True)
    img.filepath_raw = os.path.join(bake_dir, f'{img_name}.<UDIM>.exr')
    if replace_files:
        # An invalidated EXR can still be hard-linked to another run.
        for tile in img.tiles:
            Path(img.filepath_raw.replace('<UDIM>', str(tile.number))).unlink(missing_ok=True)
    img.save()
    phase_end('exr_save', t1)
    stats = []
    t2 = phase_begin('readback_stats')
    defer_readback = os.environ.get('LM_DEFER_READBACK') == '1'
    for t in img.tiles:
        p = img.filepath_raw.replace('<UDIM>', str(t.number))
        if os.path.getsize(p) <= 0:
            raise RuntimeError(f'Missing pixel data in baked EXR: {p}')
        if not defer_readback:
            chk = bpy.data.images.load(p)
            px = np.empty(len(chk.pixels), dtype=np.float32)
            chk.pixels.foreach_get(px)
            px = px.reshape(-1, 4)
            rgb = px[:, :3]
            lit = px[:, 3] > 0
            black = lit & (rgb.max(axis=1) <= 0)
            stats.append((t.number, round(float(lit.mean()), 3), round(float(rgb[lit].mean()) if lit.any() else 0.0, 4),
                          int(black.sum())))
            bpy.data.images.remove(chk)
    phase_end('readback_stats', t2)
    if defer_readback:
        print('BAKED', obj_name, f'{sec:.1f}s', 'tiles', [t.number for t in img.tiles], '(pixel stats in post)', flush=True)
    else:
        print('BAKED', obj_name, f'{sec:.1f}s', 'tiles (number, written, mean, written_black_texels)', stats, flush=True)


if bake_dir:
    use_gpu()
    # LM_ALPHA_SHEET: 'auto' (default) bakes the opacity sheet only when a material's opacity
    # cannot be read by the web from the material itself; '1' always; '0' never.
    alpha_mode = os.environ.get('LM_ALPHA_SHEET', 'auto')
    unresolved = web_alpha_unresolved(mats) if alpha_mode == 'auto' else []
    print('ALPHA_SHEET', json.dumps({'mode': alpha_mode, 'unresolved': unresolved,
                                     'bake': alpha_mode == '1' or bool(unresolved)}), flush=True)
    if alpha_mode == '1' or (alpha_mode == 'auto' and unresolved):
        # Opacity on the lightmap UV for the web viewer (the old pipeline's mask pass, R):
        # the engine's AP alpha that BAKE_WHITE receives, emitted and baked (EMIT, 1 sample).
        # Unwritten texels stay 1 (opaque) so bilinear edges never punch holes.
        # LM_ALPHA_TILES_PER_BAKE tiles per bake call (default 2, like the page workers): one call over all
        # tiles held ~18 GB in RAM on an 11-tile dev floorplan and spilled the GPU into host memory (13+ min,
        # 2026-11-19). A face is baked only into a tile its UV lies in, so the tiles come out the same.
        ta = phase_begin('alpha_bake')
        per_bake = max(1, int(os.environ.get('LM_ALPHA_TILES_PER_BAKE', '2')))
        undo_a = []
        opaque_mats = set()
        for m in mats:
            tree = m.node_tree
            gn = tree.nodes.get('BAKE_WHITE')
            outn = next(n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output)
            old = outn.inputs['Surface'].links[0].from_socket if outn.inputs['Surface'].is_linked else None
            em = tree.nodes.new('ShaderNodeEmission'); em.name = 'ALPHA_EMIT'
            src_a = gn.inputs['Alpha'] if gn else None
            if src_a is not None and src_a.is_linked:
                tree.links.new(src_a.links[0].from_socket, em.inputs['Color'])
            else:
                v = float(src_a.default_value) if src_a is not None else 1.0
                em.inputs['Color'].default_value = (v, v, v, 1)
            tree.links.new(em.outputs['Emission'], outn.inputs['Surface'])
            tex = tree.nodes['BAKE_TARGET']
            undo_a.append((tree, outn, old, em, tex, tex.image))
            # opaque = the emitted opacity is a constant 1, or the alpha output of an image with no alpha below 1:
            # such faces bake 1 into a sheet already filled with 1
            if src_a is not None and src_a.is_linked:
                if _image_alpha_opaque(src_a.links[0]):
                    opaque_mats.add(m.name)
            elif float(em.inputs['Color'].default_value[0]) >= 1.0:
                opaque_mats.add(m.name)
        scene.cycles.bake_type = 'EMIT'
        spp_keep = scene.cycles.samples
        scene.cycles.samples = 1
        bake_device_line('alpha')
        os.makedirs(bake_dir, exist_ok=True)
        # Heavy furniture (more than LM_PAGE_HEAVY_FACES): each call bakes a copy of only the faces whose
        # UV lies in its tiles. EMIT reads no other geometry, so the texels are the same, but Cycles no
        # longer loads the whole mesh per call: 12 calls over 13.8 M faces took 518 s and were the bake's
        # memory peak (21.2 GB, BDCG 2026-12-03).
        alpha_parts = len(me.polygons) > int(os.environ.get('LM_PAGE_HEAVY_FACES', '8000000'))
        alpha_stack = contextlib.ExitStack()
        # A tile none of whose faces has a non-constant or < 1 opacity bakes 1 everywhere, which the white fill
        # already holds: it is saved white without a bake call (same PNG). LM_ALPHA_SKIP_OPAQUE=0 bakes every tile.
        alpha_tiles = None
        if os.environ.get('LM_ALPHA_SKIP_OPAQUE', '1') == '1':
            slot_opaque = np.array([bool(s.material and s.material.name in opaque_mats) for s in obj.material_slots]
                                   or [False])
            fmi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', fmi)
            see = ~slot_opaque[np.clip(fmi, 0, len(slot_opaque) - 1)]
            alpha_tiles = set()
            if see.any():
                fls = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', fls)
                flt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', flt)
                uv_all = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[UV].data.foreach_get('uv', uv_all)
                uv_all = uv_all.reshape(-1, 2)[np.repeat(see, flt)]
                alpha_tiles = set((1001 + np.floor(uv_all[:, 0]) + 10 * np.floor(uv_all[:, 1])).astype(np.int64).tolist())
                del uv_all, fls, flt
            del fmi, see
            print('ALPHA_TILES', sorted(alpha_tiles), 'of', list(tiles), 'opaque materials', len(opaque_mats), 'of',
                  len(mats), flush=True)
        if alpha_parts:
            import orient_probe
            alpha_stack.enter_context(orient_probe.source_arrays(me))
            luv = np.empty(len(me.loops) * 2, np.float32)
            me.uv_layers[UV].data.foreach_get('uv', luv)
            luv = luv.reshape(-1, 2)
            corner_tile = (1001 + np.floor(luv[:, 0]) + 10 * np.floor(luv[:, 1])).astype(np.int32)
            loop_start = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', loop_start)
            loop_total = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', loop_total)
            centre = np.add.reduceat(luv, loop_start, axis=0) / loop_total[:, None]
            face_tile = (1001 + np.floor(centre[:, 0]) + 10 * np.floor(centre[:, 1])).astype(np.int32)
            del luv, centre, loop_total
            orient_probe._release(me)
            selected = [o for o in scene.objects if o.select_get()]
            active, hide_keep = vl.objects.active, obj.hide_render
        for g0 in range(0, len(tiles), per_bake):
            group = tiles[g0:g0 + per_bake]
            aimg = bpy.data.images.new(f'{obj_name}_alpha', tile_px, tile_px, alpha=False, float_buffer=False, tiled=True)
            aimg.colorspace_settings.name = 'Non-Color'       # store the opacity value as is
            aimg.tiles[0].number = group[0]
            for t in group[1:]:
                aimg.tiles.new(tile_number=t)
            for t in aimg.tiles:
                aimg.tiles.active = t
                with bpy.context.temp_override(edit_image=aimg):
                    bpy.ops.image.tile_fill(color=(1, 1, 1, 1), width=tile_px, height=tile_px, float=False, alpha=False)
            if alpha_tiles is not None and not (set(group) & alpha_tiles):
                aimg.filepath_raw = os.path.join(bake_dir, f'{obj_name}_alpha.<UDIM>.png')
                aimg.file_format = 'PNG'
                aimg.save()
                print('ALPHA_GROUP', group, 'opaque, not baked', flush=True)
                bpy.data.images.remove(aimg)
                continue
            for _tree, _outn, _old, _em, tex, _im0 in undo_a:
                tex.image = aimg
            tg = time.perf_counter()
            part = None
            if alpha_parts:
                # a face that crosses into these tiles counts too (centre or any corner)
                sel = np.flatnonzero(np.isin(face_tile, group)
                                     | np.logical_or.reduceat(np.isin(corner_tile, group), loop_start))
                if len(sel):
                    pme = orient_probe._copy(me, sel, UV, f'{obj_name}_ALPHA', back=False, attrs=True)
                    pme.use_auto_texspace = False       # Generated coordinates of the whole mesh
                    pme.texspace_location, pme.texspace_size = me.texspace_location[:], me.texspace_size[:]
                    part = bpy.data.objects.new(f'{obj_name}_ALPHA', pme)
                    part.matrix_world = obj.matrix_world
                    scene.collection.objects.link(part)
                    pme.uv_layers.active = pme.uv_layers[UV]
                    for o in scene.objects:
                        o.select_set(False)
                    part.select_set(True)
                    vl.objects.active = part
                    obj.hide_render = True
            if part is not None or not alpha_parts:
                bpy.ops.object.bake(type='EMIT')
            if part is not None:
                bpy.data.objects.remove(part)
                bpy.data.meshes.remove(pme)
                obj.hide_render = hide_keep
                for o in selected:
                    o.select_set(True)
                vl.objects.active = active
            aimg.filepath_raw = os.path.join(bake_dir, f'{obj_name}_alpha.<UDIM>.png')
            aimg.file_format = 'PNG'
            aimg.save()
            print('ALPHA_GROUP', group, round(time.perf_counter() - tg, 1),
                  'faces', len(sel) if alpha_parts else len(me.polygons), flush=True)
            bpy.data.images.remove(aimg)
        alpha_stack.close()
        scene.cycles.samples = spp_keep
        scene.cycles.bake_type = 'COMBINED'
        for tree, outn, old, em, tex, im0 in undo_a:
            tree.nodes.remove(em)
            if old is not None:
                tree.links.new(old, outn.inputs['Surface'])
            tex.image = im0
        phase_end('alpha_bake', ta)
    if os.environ.get('LM_SKIP_COMBINED') == '1':
        # page split: this run only orients, saves the setup blend and bakes the alpha sheet;
        # the page workers (LM_TILES, LM_NO_SAVE) bake the Combined pages from that blend
        print('TOTAL', f'{time.perf_counter() - T_START:.1f}', flush=True)
        raise SystemExit(0)
    two_sided = os.environ.get('LM_TWO_SIDED') in ('1', 'sheet')
    page_worker = None
    if requested and os.environ.get('LM_NO_SAVE') == '1' and len(me.polygons) > int(
            os.environ.get('LM_PAGE_HEAVY_FACES', '8000000')):
        from furniture_page import FurniturePage
        if any(len(group) != 1 for group in groups):
            raise ValueError('Heavy furniture must bake one atlas page at a time')
        page_worker = FurniturePage(obj, UV, os.environ.get('LM_FURN_ITEM_REPORT'))
    if two_sided and page_worker is None:
        add_back_faces(obj)
    checkpoint_dir = os.environ.get('LM_PAGE_CHECKPOINT')
    if checkpoint_dir:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import page_checkpoint
    # page workers copy the heavy mesh twice per page: read its layers once (orient_probe.source_arrays)
    import orient_probe
    with orient_probe.source_arrays(me) if page_worker is not None else contextlib.nullcontext():
        for index, group in enumerate(groups):
            back = [t + 10 * B_ROWS for t in group] if two_sided else []
            if index:
                # Drop the previous buffers before allocating the next 4K pages.
                bpy.data.images.remove(img)
                img = target_image(group + back, tile_px)
                for material in mats:
                    material.node_tree.nodes['BAKE_TARGET'].image = img
            else:
                for number in back:
                    tile = img.tiles.new(tile_number=number)
                    img.tiles.active = tile
                    with bpy.context.temp_override(edit_image=img):
                        bpy.ops.image.tile_fill(color=(0, 0, 0, 0), width=tile_px, height=tile_px, float=True, alpha=True)
            if page_worker is None:
                print('BAKE_GROUP', group, 'faces', len(obj.data.polygons), flush=True)
                bake_group(img, replace_files=bool(checkpoint_dir))
            else:
                front_faces, caster_faces = page_worker.faces(group[0], reach=15.0)
                print('BAKE_PAGE_FACES', group, len(front_faces), 'casters', len(caster_faces), flush=True)
                previous_hide = obj.hide_render
                copies = []
                obj.hide_render = True
                try:
                    front = page_worker.link(scene, front_faces, 'BAKE_PAGE_FRONT')
                    copies.append(front)
                    if len(caster_faces):
                        copies.extend(page_worker.link_casters(scene, caster_faces))
                    obj.select_set(False)
                    front.data.uv_layers.active = front.data.uv_layers[UV]
                    front.select_set(True)
                    vl.objects.active = front
                    if two_sided:
                        back_obj = add_back_faces(front)
                        if back_obj is not None:
                            copies.append(back_obj)
                    bake_group(img, replace_files=bool(checkpoint_dir))
                finally:
                    page_worker.clear(copies)
                    obj.hide_render = previous_hide
            if checkpoint_dir:
                marker, files = page_checkpoint.group_files(Path(checkpoint_dir), Path(src), Path(bake_dir), group)
                page_checkpoint.save(marker, os.environ['LM_PAGE_KEY'], files)
            report(progress_stage, tiles=group)
print('TOTAL', f'{time.perf_counter() - T_START:.1f}', flush=True)
