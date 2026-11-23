"""White pre-bake blend -> one Combined bake (no separate light / shadow / AO passes).

Adds one UDIM float image per bake object, an Image Texture node (UV 'SimpleBake',
not linked to the shader, active) in each of its materials, and Bake settings, so
Render > Bake in the UI writes the whole lightmap into that image.
Run: blender -b --python combined_setup.py -- <in.blend> <out.blend> <object> <tile_px> [bake_dir]
With bake_dir the bake also runs and the image is saved there as <object>_combined.<UDIM>.exr
(the saved blend stays unbaked).
"""
import json, os, sys, time
import bpy
import numpy as np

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

# UDIM tiles that the SimpleBake UV actually uses: the page of every face centre, plus every page
# a UV corner lies clearly inside. A corner a hair outside its page edge (v = -0.0001 next to a
# bottom-row page, prod office 2026-11-23) named page 996, which is no UDIM page: Blender made no
# tile for it and the bake stopped on the missing file.
uv = np.empty(len(me.loops) * 2, dtype=np.float32)
me.uv_layers[UV].data.foreach_get('uv', uv)
uv = uv.reshape(-1, 2)
_EPS = 1e-3


def _page(u, v):
    fu, fv = np.floor(u), np.floor(v)
    ok = (fu >= 0) & (fu < 10) & (fv >= 0)
    return (1001 + fu + 10 * fv).astype(int), ok


_ls = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', _ls)
_lt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', _lt)
_ft, _fok = _page(np.add.reduceat(uv[:, 0], _ls) / _lt, np.add.reduceat(uv[:, 1], _ls) / _lt)
_lp, _lok = _page(uv[:, 0], uv[:, 1])
_fr = uv - np.floor(uv)
_lok &= ((_fr > _EPS) & (_fr < 1 - _EPS)).all(1)
tiles = sorted(set(_ft[_fok].tolist()) | set(_lp[_lok].tolist()))
_out = int((~_fok).sum())
if _out:
    print('UV_OUTSIDE_ATLAS faces', _out, flush=True)
# LM_TILES=1001,1004: bake only these atlas pages (one worker / GPU per page group). The whole
# scene stays loaded, so every page still gets the shadows of all space and furniture; faces
# whose UV lies on another page have no image tile here and are not baked by this worker.
if os.environ.get('LM_TILES'):
    want_tiles = {int(t) for t in os.environ['LM_TILES'].split(',')}
    if not want_tiles <= set(tiles):
        raise SystemExit(f'LM_TILES {sorted(want_tiles)} not all in the atlas pages {tiles}')
    tiles = [t for t in tiles if t in want_tiles]

img_name = f'{obj_name}_combined'
old = bpy.data.images.get(img_name)
if old:
    bpy.data.images.remove(old)
# Page split setup run (LM_SKIP_COMBINED=1): it only orients, bakes the alpha sheet and saves the
# setup blend; every page worker removes this image and makes its own pages at tile_px. Blank
# full-size pages here cost 4.2 GB (21 x 4096 float) plus 5.9 GB more when packed (prod office,
# 2026-11-23, 16 GB before the probe), and each later stage that opens the setup blend loads them
# again. A small placeholder keeps the same image, tiles and nodes in the blend.
img_px = 64 if os.environ.get('LM_SKIP_COMBINED') == '1' else tile_px
# Coverage: the bake image has an alpha channel cleared to 0. Cycles writes alpha 1 on every
# texel it bakes (margin included), so combined_post can tell an unwritten texel (alpha 0)
# from a written black one (alpha 1, RGB 0: a real deep shadow). RGB > 0 used to be the test.
img = bpy.data.images.new(img_name, img_px, img_px, alpha=True, float_buffer=True, tiled=True)
img.tiles[0].number = tiles[0]
for t in tiles[1:]:
    img.tiles.new(tile_number=t)
for t in img.tiles:  # new UDIM tiles have no pixel buffer until filled
    img.tiles.active = t
    with bpy.context.temp_override(edit_image=img):
        bpy.ops.image.tile_fill(color=(0, 0, 0, 0), width=img_px, height=img_px, float=True, alpha=True)
img.file_format = 'OPEN_EXR'
print('MEM', 'combined_image', len(tiles), json.dumps(_rss_gb()), flush=True)
# Pack the blank UDIMs only when a setup blend will be saved. Page workers
# already have initialized buffers and write their baked EXRs directly.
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
    """The device state Cycles will read, right before a bake call."""
    prefs = bpy.context.preferences.addons['cycles'].preferences
    print('BAKE_DEVICE', label, json.dumps({
        'scene_device': scene.cycles.device, 'compute_device_type': prefs.compute_device_type,
        'enabled': [d.name + ' (' + d.type + ')' for d in prefs.devices if d.use],
        'samples': scene.cycles.samples, 'bake_type': scene.cycles.bake_type,
        'adaptive': scene.cycles.use_adaptive_sampling, 'time_limit': scene.cycles.time_limit,
        'denoise': scene.cycles.use_denoising}), flush=True)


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
    Mix A input, Separate Color, Normal Map) or image x constant (Math Multiply). The source
    linked to BAKE_WHITE 'Alpha' is that same AP source (white_materials.py)."""
    PASS = {'REROUTE', 'SEPARATE_COLOR', 'SEPRGB', 'SEPARATE_RGB', 'MIX', 'MIX_RGB'}
    bad = []
    for m in materials:
        gn = m.node_tree.nodes.get('BAKE_WHITE')
        s = gn.inputs['Alpha'] if gn is not None else None
        if s is None or not s.is_linked:
            continue
        n = s.links[0].from_node
        if n.type == 'MATH' and n.operation == 'MULTIPLY':
            lk = [i for i in n.inputs[:2] if i.is_linked]
            if len(lk) != 1:
                bad.append((m.name, 'MATH')); continue
            n = lk[0].links[0].from_node
        hops = 0
        while n.type in PASS and hops < 6:
            ins = [i for i in n.inputs if i.is_linked]
            if not ins:
                break
            n = ins[0].links[0].from_node; hops += 1
        if n.type != 'TEX_IMAGE':
            bad.append((m.name, n.type))
    return bad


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
        scene.cycles.bake_type = 'EMIT'
        spp_keep = scene.cycles.samples
        scene.cycles.samples = 1
        bake_device_line('alpha')
        os.makedirs(bake_dir, exist_ok=True)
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
            for _tree, _outn, _old, _em, tex, _im0 in undo_a:
                tex.image = aimg
            tg = time.perf_counter()
            bpy.ops.object.bake(type='EMIT')
            aimg.filepath_raw = os.path.join(bake_dir, f'{obj_name}_alpha.<UDIM>.png')
            aimg.file_format = 'PNG'
            aimg.save()
            print('ALPHA_GROUP', group, round(time.perf_counter() - tg, 1), flush=True)
            bpy.data.images.remove(aimg)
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
    if os.environ.get('LM_TWO_SIDED') in ('1', 'sheet'):
        # Both sides in ONE bake: a flipped copy of the mesh, FLIP_GAP behind the surface,
        # its UV moved B_ROWS UDIM rows up (furn_lm.add_flipped_copy). The post step keeps
        # the lit side per texel. Only for the bake; the saved blend above stays one-sided.
        # 'sheet': only the open-sheet regions orient_probe marked (curtains, shades).
        FLIP_GAP, B_ROWS = 0.002, 3
        dme = me.copy()
        if os.environ.get('LM_TWO_SIDED') == 'sheet':
            import bmesh
            sh = np.zeros(len(dme.polygons), bool)
            dme.attributes['lm_sheet'].data.foreach_get('value', sh)
            bm = bmesh.new(); bm.from_mesh(dme); bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.flatnonzero(~sh)], context='FACES')
            bm.to_mesh(dme); bm.free()
        dme.flip_normals()
        dme.update()
        co = np.empty(len(dme.vertices) * 3, np.float32); dme.vertices.foreach_get('co', co)
        vn = np.empty(len(dme.vertices) * 3, np.float32); dme.vertices.foreach_get('normal', vn)
        dme.vertices.foreach_set('co', co + vn * FLIP_GAP)
        duv = np.empty(len(dme.loops) * 2, np.float32); dme.uv_layers[UV].data.foreach_get('uv', duv)
        duv[1::2] += B_ROWS
        dme.uv_layers[UV].data.foreach_set('uv', duv)
        dme.update()
        dup = bpy.data.objects.new(obj.name + '_B', dme)
        dup.matrix_world = obj.matrix_world
        for col in obj.users_collection:
            col.objects.link(dup)
        for o in scene.objects:
            o.select_set(False)
        dup.select_set(True)
        obj.select_set(True)
        vl.objects.active = obj
        bpy.ops.object.join()
        me = obj.data
        me.uv_layers.active = me.uv_layers[UV]
        for t in tiles:
            nt = img.tiles.new(tile_number=t + 10 * B_ROWS)
            img.tiles.active = nt
            with bpy.context.temp_override(edit_image=img):
                bpy.ops.image.tile_fill(color=(0, 0, 0, 0), width=tile_px, height=tile_px, float=True, alpha=True)
        print('TWO_SIDED faces', len(me.polygons), 'tiles', len(img.tiles), flush=True)
    bake_device_line('combined')
    t0 = phase_begin('combined_bake')
    bpy.ops.object.bake(type='COMBINED')
    sec = time.perf_counter() - t0
    phase_end('combined_bake', t0)
    t1 = phase_begin('exr_save')
    os.makedirs(bake_dir, exist_ok=True)
    img.filepath_raw = os.path.join(bake_dir, f'{img_name}.<UDIM>.exr')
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
print('TOTAL', f'{time.perf_counter() - T_START:.1f}', flush=True)
