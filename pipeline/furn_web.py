"""Furniture lightmap -> web (low + high modes on one geometry).

Sheets per object (furn = ordinary 1K tiles, furnsp = alpha/reflective 512 tiles):
  light  : max(front, flipped) irradiance, colour kept, brightness / (brightness + ref),
           ref = SPACE median (same scale as the space)
  shadow : max(front, flipped) AO, plain multiply; alpha texels get 1 (no AO on glass)
  albedo : low-mode colour (one baked sheet), furnsp keeps opacity in A
  emit   : low-mode emission;  rome: furnsp low-mode roughness/metal
  Empty texels are filled from their neighbours (tiny triangles had no texel).
Meshes are split per (material, tile): low mode reads the tile sheets, high mode reads
the material's own uploaded PBR textures on TEXCOORD_0 (original UV, tiling kept);
both use the lightmap on TEXCOORD_1.
Also exported: env.jpg (scene world HDRI for reflections), filters.glb (wall-gap strips,
one flat colour).
Run: blender -b --python furn_web.py -- <furn_work> <furn_out> <space_out> <web_dir>
"""
import json
import re
import sys
from pathlib import Path

import bpy
import numpy as np

import math
import os

work, out, space_out, web = map(Path, sys.argv[sys.argv.index('--') + 1:])
HIGH = os.environ.get('FURN_MODE', 'low') == 'high'
LM, TEX = web / 'lm', web / 'ftex'
for d in (LM, TEX):
    d.mkdir(parents=True, exist_ok=True)
UNIT = 0.1
TEX_MAX = 1024
# space median irradiance: only the old per-pass maps (light / shadow EXRs) use it; the
# Combined path has none of them in <furn_out>, so the space report is optional
_rp = space_out / 'report_post.json'
ref = json.loads(_rp.read_text())['median_irradiance'] if _rp.exists() else None
OBJECTS = {'Furniture_High': 'furnhi'} if HIGH else {'Furniture_Lightmap': 'furn', 'Furniture_Special': 'furnsp'}
for prefix in OBJECTS.values():
    for old in LM.glob(f'{prefix}_*'):
        old.unlink()
# FURN_SHEETS_ONLY=1: geometry and materials unchanged since the last export (same
# unwrap), so only the baked sheets are rewritten; the 3.9M-face glb export and the
# 734 material textures are kept. Material textures are always reused when present.
SHEETS_ONLY = os.environ.get('FURN_SHEETS_ONLY') == '1'


def load(path):
    img = bpy.data.images.load(str(path), check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(-1, 4)[:, :3], (w, h)


def save(path, rgba, size):
    img = bpy.data.images.new(path.stem, size[0], size[1], alpha=True)
    img.colorspace_settings.name = 'Non-Color'
    if rgba.shape[1] == 3:
        rgba = np.concatenate([rgba, np.ones((rgba.shape[0], 1), np.float32)], 1)
    img.pixels.foreach_set(np.clip(rgba, 0, 1).astype(np.float32).ravel())
    img.filepath_raw = str(path)
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


def to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= .0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - .055)


def fill(values, covered, size, iterations=64):
    """Push covered texels into empty neighbours (4-neighbour average, repeated)."""
    w, h = size
    v = values.reshape(h, w, -1).copy()
    m = covered.reshape(h, w).copy()
    for _ in range(iterations):
        if m.all():
            break
        acc = np.zeros_like(v)
        cnt = np.zeros((h, w, 1), np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sv = np.roll(v, (dy, dx), (0, 1))
            sm = np.roll(m, (dy, dx), (0, 1))[..., None]
            acc += sv * sm
            cnt += sm
        grow = (~m) & (cnt[..., 0] > 0)
        v[grow] = acc[grow] / cnt[grow]
        m |= grow
    return v.reshape(values.shape)


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import base_floor  # noqa: E402  (too-dark base colours raised to a floor)
import color_eval  # noqa: E402  (base colour of node chains the web cannot read)
import lm_clean  # noqa: E402  (coverage raster, despeckle, seam-safe blur)

# Post-denoise clean-up passes (masked 3x3 mean, covered texels of the same island only).
BLUR_LIGHT = int(os.environ.get('LM_BLUR_LIGHT', 2))
BLUR_SHADOW = int(os.environ.get('LM_BLUR_SHADOW', 3))
true_cov = {}
if HIGH:
    first = next(iter(sorted(out.glob('furnhi_light.*.exr'))), None)
    if first is not None:
        _, csize = load(first)
        true_cov = lm_clean.coverage('Furniture_High', work / 'furn_unwrap_high.blend', 'SimpleBake', csize)
        print('FURN_WEB coverage tiles', sorted(true_cov), flush=True)

stats = {'ref_irradiance': ref}
for prefix in OBJECTS.values():
    for shadow_path in sorted(out.glob(f'{prefix}_shadow.*.exr')):
        t = int(shadow_path.stem.split('.')[-1])
        l_a, size = load(out / f'{prefix}_light.{t}.exr')
        s_a, _ = load(out / f'{prefix}_shadow.{t}.exr')
        # high bakes no flipped (_b) sheets any more (faces are wound to their open side)
        two_sided = (out / f'{prefix}_light_b.{t}.exr').exists()
        l_b = load(out / f'{prefix}_light_b.{t}.exr')[0] if two_sided else l_a
        s_b = load(out / f'{prefix}_shadow_b.{t}.exr')[0] if two_sided else s_a
        pick_b = l_b.mean(1) > l_a.mean(1)
        if prefix == 'furnhi':
            # side choice from the 3x3 mean, not per texel: per-texel max of two sides
            # flipped between neighbours and left salt-and-pepper texels
            w_, h_ = size
            allm = np.ones(len(pick_b), bool)
            cm = true_cov.get(t, allm)
            pick_b = (lm_clean.box3(l_b.mean(1)[:, None], cm, w_, h_)[:, 0]
                      > lm_clean.box3(l_a.mean(1)[:, None], cm, w_, h_)[:, 0])
        light = np.where(pick_b[:, None], l_b, l_a)
        # shadow follows the side the light sheet picked
        ns_a = out / f'{prefix}_shadowns.{t}.exr'
        if ns_a.exists():
            # shadow = direct / direct without furniture shadows (1 = unshadowed)
            n_a = load(ns_a)[0].mean(1)
            n_b = load(out / f'{prefix}_shadowns_b.{t}.exr')[0].mean(1) if two_sided else n_a
            ratio = lambda d, n: np.where(n > 1e-4, np.clip(d / np.maximum(n, 1e-4), 0, 1), 1.0)
            shadow = np.where(pick_b, ratio(s_b.mean(1), n_b), ratio(s_a.mean(1), n_a))
        else:
            shadow = np.where(pick_b, s_b.mean(1), s_a.mean(1))
        light = light / (light.mean(1) + ref)[:, None]
        if prefix == 'furnhi':
            aob = out / f'{prefix}_aoboth.{t}.exr'
            if aob.exists():                     # merged pass: R = front AO, G = flipped AO
                ab, _ = load(aob)
                ao_a, ao_b = ab[:, 0:1].repeat(3, 1), ab[:, 1:2].repeat(3, 1)
            else:
                ao_a, _ = load(out / f'{prefix}_ao.{t}.exr')
                ao_b = load(out / f'{prefix}_ao_b.{t}.exr')[0] if two_sided else ao_a
            ao = np.maximum(ao_a.mean(1), ao_b.mean(1))   # contact AO: the open side
            # high: only light / shadow + the engine's effective opacity on UV2.
            mask, _ = load(out / f'{prefix}_mask.{t}.exr')   # R opacity, G lamp mask
            a = mask[:, 0]
            covered = (ao > 1e-3) | (np.maximum(l_a.mean(1), l_b.mean(1)) > 1e-6) | (a > 1e-4)
            # Buried texels (mask B, furn_lm.mark_buried): faces pushed inside another
            # piece (bed pillow into the headboard) bake black. They are never seen,
            # but bled black onto the visible faces next to them; treat them as empty
            # so fill() takes the visible neighbours' values.
            # Only texels that also baked dark: a lit face wrongly flagged (thin shells)
            # keeps its own value, and a large flagged area never ends up unfilled (0).
            buried = (mask[:, 2] > .5) & (np.maximum(l_a.mean(1), l_b.mean(1)) < .05 * ref)
            covered &= ~buried
            stats[f'{prefix}.{t}.buried'] = round(float(buried.mean()), 4)
            # Clean-up only on texels the triangles really cover (bake margin excluded):
            # islands sit apart with empty gaps, so the blur never crosses a UV seam into
            # another island or piece. The margin is re-filled from the cleaned values.
            if t in true_cov:
                # true_cov = texels a triangle touches; only those the bake actually WROTE
                # are data. Sub-texel triangles (bed duvet: 0.3 texel per face) touch a
                # texel whose centre is outside them, the bake never writes it and it
                # reads 0; treated as data it stayed black (top-view check: duvet faces
                # facing up read 0.001 front / 0 back). Unwritten ones are filled below.
                written = (np.maximum(l_a.mean(1), l_b.mean(1)) > 1e-6) | (ao > 1e-3)
                covered = true_cov[t] & written & ~buried
            light, nl = lm_clean.clean(light, covered, size, BLUR_LIGHT)
            sh2, ns_ = lm_clean.clean(np.stack([shadow, ao], 1), covered, size, BLUR_SHADOW)
            shadow, ao = sh2[:, 0], sh2[:, 1]
            stats[f'{prefix}.{t}.despeckled'] = [nl, ns_]
            # (no AO cut here: the web shader drops AO only on blend materials.
            #  Cutting it per texel wiped AO off rugs / blankets with a few soft texels.)
            lamp = mask[:, 1:2] * np.array([[1.0, 0.93, 0.82]], np.float32)
            # One fill for all sheets (same coverage): was 5 fills x 3 channels per tile.
            f = fill(np.concatenate([to_srgb(lamp), light, shadow[:, None], ao[:, None], a[:, None]], 1),
                     covered, size)
            grey = lambda col: np.repeat(f[:, col:col + 1], 3, 1)
            save(LM / f'{prefix}_lamp.{t}.png', f[:, 0:3], size)
            save(LM / f'{prefix}_light.{t}.png', f[:, 3:6], size)
            save(LM / f'{prefix}_shadow.{t}.png', grey(6), size)
            save(LM / f'{prefix}_ao.{t}.png', grey(7), size)
            save(LM / f'{prefix}_alpha.{t}.png', grey(8), size)
            # one-sheet shade (viewer mix baked in, shade_params.json); glass: no shadow / AO
            save(LM / f'{prefix}_shade.{t}.png',
                 lm_clean.shade_factor(f[:, 3:6], f[:, 6], f[:, 7], (f[:, 8] >= .98).astype(np.float32)), size)
            stats[f'{prefix}.{t}'] = {'covered': round(float(covered.mean()), 3),
                                      'opacity_lt_0.98': round(float((a[covered] < .98).mean()), 3)}
            continue
        albedo, _ = load(out / f'{prefix}_albedo.{t}.exr')
        emit, _ = load(out / f'{prefix}_emit.{t}.exr')
        covered = (s_a.mean(1) + s_b.mean(1) > 1e-3) | (albedo.max(1) > 1e-4)
        col = to_srgb(albedo)
        if prefix == 'furnsp':
            alpha, _ = load(out / f'{prefix}_alpha.{t}.exr')
            a = alpha[:, 0]
            shadow = np.where(a < .98, 1.0, shadow)   # glass: no AO smudges
            col = np.concatenate([col, a[:, None]], 1)
            rome, _ = load(out / f'{prefix}_rome.{t}.exr')
            save(LM / f'{prefix}_rome.{t}.png', fill(rome, covered, size), size)
        sh = np.repeat(shadow[:, None], 3, 1)
        save(LM / f'{prefix}_light.{t}.png', fill(light, covered, size), size)
        save(LM / f'{prefix}_shadow.{t}.png', fill(sh, covered, size), size)
        save(LM / f'{prefix}_emit.{t}.png', fill(to_srgb(emit), covered, size), size)
        if (out / f'{prefix}_lamp.{t}.exr').exists():
            lamp, _ = load(out / f'{prefix}_lamp.{t}.exr')
            save(LM / f'{prefix}_lamp.{t}.png', fill(to_srgb(lamp), covered, size), size)
        save(LM / f'{prefix}_albedo.{t}.png', fill(col, covered, size), size)
        stats[f'{prefix}.{t}'] = {'covered': round(float(covered.mean()), 3),
                                  'shadow_mean': round(float(shadow[covered].mean()), 3) if covered.any() else None,
                                  'emit_texels': int((emit.max(1) > .01).sum())}
print('FURN_WEB sheets', json.dumps(stats), flush=True)
if SHEETS_ONLY:
    print('FURN_WEB sheets-only done', flush=True)
    sys.exit(0)

import resource


def mem(stage):
    print('FURN_WEB_MEM', stage, f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576:.1f}GB peak',
          flush=True)


bpy.ops.wm.open_mainfile(filepath=str(work / ('furn_unwrap_high.blend' if HIGH else 'furn_unwrap.blend')))
scene = bpy.data.scenes['Scene']
mem('open')

# ---------------------------------------------------------------- environment
env_node = next((n for n in scene.world.node_tree.nodes if n.type == 'TEX_ENVIRONMENT' and n.image), None)
env = None
if not os.environ.get('WEB_PACKED_SPACE') and env_node is not None and env_node.image.size[0]:
    img = env_node.image.copy()
    img.scale(2048, 1024)
    img.filepath_raw = str(web / 'env.jpg')
    img.file_format = 'JPEG'
    img.save()
    env = 'env.jpg'
print('FURN_WEB env', env, env_node and env_node.image.name, flush=True)


# ---------------------------------------------------------------- high-mode material textures
def source_image(socket):
    """(image, channel name, mapping) feeding socket, following reroutes / Separate Color."""
    if not socket.is_linked:
        return None
    link = socket.links[0]
    node, out_name = link.from_node, link.from_socket.name
    while node.type == 'REROUTE' and node.inputs[0].is_linked:
        link = node.inputs[0].links[0]
        node, out_name = link.from_node, link.from_socket.name
    # A colour Mix in front of the texture (e.g. RE_SurfaceFur_Tip ADD on rugs):
    # the uploaded texture is its A input.
    hops = 0
    while node.type in ('MIX', 'MIX_RGB') and hops < 4:
        a = next((s for s in node.inputs if s.enabled and s.identifier in ('A_Color', 'Color1') and s.is_linked), None)
        if a is None:
            break
        link = a.links[0]
        node, out_name = link.from_node, link.from_socket.name
        hops += 1
    if node.type in ('SEPARATE_COLOR', 'SEPRGB', 'SEPARATE_RGB') and node.inputs[0].is_linked:
        link = node.inputs[0].links[0]
        node, out_name = link.from_node, 'Color'
    if node.type == 'NORMAL_MAP' and node.inputs['Color'].is_linked:
        return source_image(node.inputs['Color'])
    if node.type != 'TEX_IMAGE' or node.image is None or not node.image.size[0]:
        return None
    mp = None
    vec = node.inputs['Vector']
    if vec.is_linked and vec.links[0].from_node.type == 'MAPPING':
        m = vec.links[0].from_node
        mp = {k.lower(): [round(v, 6) for v in m.inputs[k].default_value] for k in ('Location', 'Rotation', 'Scale')}
    return node.image, out_name, mp


saved_tex = {}


def save_tex(img):
    if img.name in saved_tex:
        return saved_tex[img.name]
    stem = re.sub(r'[^A-Za-z0-9_-]', '_', img.name)[:48] + f'_{len(saved_tex)}'
    path = TEX / (stem + '.png')
    if path.exists():   # same image, same order as last export: reuse
        saved_tex[img.name] = 'ftex/' + path.name
        return saved_tex[img.name]
    c = img.copy()
    if max(c.size) > TEX_MAX:
        k = TEX_MAX / max(c.size)
        c.scale(max(1, int(c.size[0] * k)), max(1, int(c.size[1] * k)))
    c.filepath_raw = str(path)
    c.file_format = 'PNG'
    c.save()
    bpy.data.images.remove(c)
    # img.copy() decoded the source; drop its pixels again. 724 textures of an office stayed decoded at once
    # (+6.8 GB before the furniture was even split, 1p-kTB62TB6DyX4-mV4jFA).
    img.buffers_free()
    saved_tex[img.name] = 'ftex/' + path.name
    return saved_tex[img.name]


tex_stats = {}


def colour_stats(img):
    """(mean linear RGB, 99th percentile of the largest channel) of a colour texture, from a 64 px copy.

    Image.pixels are the stored values: an 8-bit sRGB image reads sRGB, a float image linear.
    Called before save_tex, which then copies the decoded pixels and frees them (one decode per texture)."""
    if img.name not in tex_stats:
        c = img.copy()
        c.scale(64, 64)
        px = np.empty(len(c.pixels), np.float32)
        c.pixels.foreach_get(px)
        srgb = not c.is_float and 'srgb' in c.colorspace_settings.name.lower()
        bpy.data.images.remove(c)
        if img.name in saved_tex:
            img.buffers_free()          # save_tex will not decode it again
        rgb = px.reshape(-1, 4)[:, :3].astype(np.float64)
        rgb = color_eval.srgb_to_linear(rgb) if srgb else rgb
        tex_stats[img.name] = rgb.mean(0), float(np.percentile(rgb.max(1), 99))
    return tex_stats[img.name]


def lift_dark(info, img):
    """Raise a too-dark base colour to base_floor.FLOOR (colour factor only, the texture is kept)."""
    mean, top = colour_stats(img) if img is not None else (None, None)
    lifted = base_floor.lift(info['color_factor'], mean, top)
    if lifted != info['color_factor']:
        print(f"[base floor] {info['name']}: colour factor {info['color_factor']} -> {lifted}", flush=True)
        info['color_factor'] = lifted


def value(socket, ch=0):
    v = socket.default_value
    return float(v[ch] if hasattr(v, '__len__') else v)


def vertex_alpha_is_one(mat, attr, out_name):
    """True when colour attribute attr is 1 (on the channel(s) the node reads) on every face using mat.

    Only those faces count: the merged Furniture_High holds 0 on faces of objects without the attribute."""
    meshes = [o.data for o in bpy.data.objects if o.type == 'MESH' and mat.name in o.data.materials]
    if not meshes:
        return False
    for me in meshes:
        ca = me.color_attributes.get(attr) if attr else me.color_attributes.active_color
        if ca is None or ca.domain not in ('CORNER', 'POINT'):
            return False        # missing attribute: Blender reads 0, the engine result is unknown here
        slots = [i for i, m in enumerate(me.materials) if m is not None and m.name == mat.name]
        n = len(me.polygons)
        mi = np.empty(n, np.int32)
        me.polygons.foreach_get('material_index', mi)
        faces = np.isin(mi, slots)
        if not faces.any():
            continue
        px = np.empty(len(ca.data) * 4, np.float32)
        ca.data.foreach_get('color', px)
        px = px.reshape(-1, 4)
        start = np.empty(n, np.int32)
        total = np.empty(n, np.int32)
        me.polygons.foreach_get('loop_start', start)
        me.polygons.foreach_get('loop_total', total)
        idx = np.concatenate([np.arange(s, s + t) for s, t in zip(start[faces], total[faces])])
        if ca.domain == 'POINT':
            loops = np.empty(len(me.loops), np.int32)
            me.loops.foreach_get('vertex_index', loops)
            idx = np.unique(loops[idx])
        sel = px[idx]
        ch = sel[:, 3] if out_name == 'Alpha' else sel[:, :3]
        if ch.size and ch.min() < .999:
            return False
    return True


def alpha_product(socket, mat, depth=0):
    """(texture source or None, constant) when socket = one texture x constants x opaque vertex colour.

    Follows MULTIPLY math nodes. Returns None for anything else (alpha sheet path)."""
    if not socket.is_linked:
        return None, float(socket.default_value)
    if depth > 6:
        return None
    s = source_image(socket)
    if s:
        return s, 1.0
    link = socket.links[0]
    node = link.from_node
    if node.type == 'ATTRIBUTE' and node.attribute_type == 'GEOMETRY':
        return (None, 1.0) if vertex_alpha_is_one(mat, node.attribute_name, link.from_socket.name) else None
    if node.type == 'VERTEX_COLOR':
        return (None, 1.0) if vertex_alpha_is_one(mat, node.layer_name, link.from_socket.name) else None
    if node.type == 'MATH' and node.operation == 'MULTIPLY':
        tex, scale = None, 1.0
        for i in node.inputs[:2]:
            r = alpha_product(i, mat, depth + 1)
            if r is None or (r[0] is not None and tex is not None):
                return None     # unknown factor or two textures
            tex = tex or r[0]
            scale *= r[1]
        return tex, scale
    return None


def colour(socket):
    if socket.is_linked and socket.links[0].from_node.type == 'RGB':
        # a solid colour node (render-engine paint finishes: DI <- RGB), not the socket's unused default
        return [round(float(x), 4) for x in list(socket.links[0].from_node.outputs[0].default_value)[:3]]
    return [round(float(x), 4) for x in list(socket.default_value)[:3]]


GROUP_COLOUR = ('Diffuse', 'Base Color', 'Albedo')


class Const:
    """Stand-in for an unlinked socket (a group without that input)."""
    is_linked = False
    links = ()

    def __init__(self, value):
        self.default_value = value


def split_opaque_faces(me, mat_index, starts, orig, high, solid=0.98):
    """Faces of a blend material whose own alpha texture reads opaque get an opaque copy of the material.

    One product material often holds a glass top and a wood body (bedside table '1.001', 2026-11-26): the whole
    material went to the transparent pass (no depth write, no AO) and the wood looked see-through. The alpha texture
    is sampled at each face's corners and centre (mapping applied, repeat), mat_index is changed in place and the
    copies are added to high."""
    nl = len(orig)
    ends = np.append(starts[1:], nl)
    for i, h in list(high.items()):
        if not (h.get('blend') and h.get('alpha_tex')):
            continue
        faces = np.flatnonzero(mat_index == i)
        if not len(faces):
            continue
        img = bpy.data.images.load(str(web / h['alpha_tex']), check_existing=True)
        w, hgt = img.size
        if not w:
            continue
        px = np.empty(w * hgt * 4, np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        a = px.reshape(hgt, w, 4)[..., 3 if h.get('alpha_ch', 'a') == 'a' else 0] * float(h.get('alpha', 1.0))
        mp = h.get('mapping') or {}
        sx, sy = (mp.get('scale') or [1, 1])[:2]
        lx, ly = (mp.get('location') or [0, 0])[:2]
        rz = (mp.get('rotation') or [0, 0, 0])[2]
        c, s = math.cos(rz), math.sin(rz)

        def alpha_at(uv):
            u, v = uv[:, 0] * sx, uv[:, 1] * sy
            u, v = c * u - s * v + lx, s * u + c * v + ly
            x = np.clip((np.mod(u, 1.0) * w).astype(np.int64), 0, w - 1)
            y = np.clip((np.mod(v, 1.0) * hgt).astype(np.int64), 0, hgt - 1)
            return a[y, x]

        loop_alpha = alpha_at(orig)
        lo = np.minimum.reduceat(loop_alpha, starts)[faces]
        centre = np.add.reduceat(orig, starts, axis=0)[faces] / (ends - starts)[faces, None]
        opaque = faces[(lo >= solid) & (alpha_at(centre) >= solid)]
        if not len(opaque) or len(opaque) == len(faces):
            continue                                   # nothing to split (all glass, or the blend flag was wrong)
        k = max(high) + 1
        high[k] = {**h, 'blend': False, 'alpha_tex': None, 'alpha': 1.0, 'name': f"{h.get('name')}__opaque"}
        mat_index[opaque] = k
        print(f'[opaque split] {h.get("name")}: {len(opaque)} of {len(faces)} faces opaque', flush=True)


# Materials whose surface could not be read: they bake / show untextured grey (0.8). Kept in the manifest
# (furniture_high.material_warnings) so a missing texture can be traced from the bake result alone.
MATERIAL_WARNINGS = []


def _known_shader(n):
    if n.type == 'BSDF_PRINCIPLED':
        return True
    if n.type != 'GROUP' or n.node_tree is None:
        return False
    return (n.node_tree.name.split('.')[0] in ('GLTF_NODE', 'Render_structure', 'Render', 'Texture_Shader')
            or any(k in n.inputs for k in GROUP_COLOUR))


def surface_shader(mat):
    """The shader node feeding the active Material Output, or - when that link is missing or ends in a node
    this exporter does not read - the material's own GLTF_NODE / Principled node (dev eP2KVvaCQby1g1DKysxBsw
    2026-12-14: a glTF car, 52 of its 53 materials came out grey 0.8 without textures). None when neither."""
    nodes = mat.node_tree.nodes
    outs = [n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output] or \
           [n for n in nodes if n.type == 'OUTPUT_MATERIAL']
    first = outs[0].inputs['Surface'].links[0].from_node if outs and outs[0].inputs['Surface'].is_linked else None
    # rpf make_sketchup_material puts a pass-through 'Z-Fighting' group between the Principled node and the
    # output (render/domain/furniture/parts.py); read the shader feeding it.
    while first is not None and first.type == 'GROUP' and first.node_tree is not None \
            and first.node_tree.name.startswith('Z-Fighting') and first.inputs and first.inputs[0].is_linked:
        first = first.inputs[0].links[0].from_node
    if first is not None and _known_shader(first):
        return first
    # prefer the engine group (the converted material), then a Principled BSDF
    found = next((n for n in nodes if n.type == 'GROUP' and _known_shader(n)), None) or \
        next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
    MATERIAL_WARNINGS.append({
        'material': mat.name,
        'surface': None if first is None else
        f"{first.type}:{first.node_tree.name if first.type == 'GROUP' and first.node_tree else first.name}",
        'outputs': len(outs), 'nodes': sorted({n.type for n in nodes}),
        'used': None if found is None else found.type})
    print('FURN_WEB material fallback', json.dumps(MATERIAL_WARNINGS[-1]), flush=True)
    return found


def high_material(mat):
    """glTF-style parameters of a GLTF_NODE / Principled material for the web high mode."""
    info = {'name': mat.name if mat else None, 'color': None, 'color_factor': [.8, .8, .8], 'normal': None,
            'rome': None, 'rough': .5, 'metal': 0.0, 'alpha_tex': None, 'alpha_ch': 'a', 'alpha': 1.0,
            'emit': None, 'emit_color': [0, 0, 0], 'emit_strength': 0.0, 'mapping': None, 'blend': False}
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return info
    sh = surface_shader(mat)
    if sh is None:
        return info
    if sh.type == 'GROUP' and sh.node_tree and sh.node_tree.name.split('.')[0] == 'GLTF_NODE':
        di, rome, nm, ap, em, es = (sh.inputs[k] for k in ('DI', 'ROME', 'NM', 'AP', 'EM', 'Emission Strength'))
        rough_s = metal_s = rome
        rough_ch, metal_ch = 1, 2
    elif sh.type == 'GROUP' and sh.node_tree and sh.node_tree.name.split('.')[0] in ('Render_structure', 'Render'):
        # The engine uses Render for patterned surfaces and Render_structure for base surfaces.
        di, nm, ap, em, es = (sh.inputs[k] for k in ('DI', 'NM', 'AP', 'EM', 'Emission Strength'))
        rough_s, metal_s, rough_ch, metal_ch, rome = sh.inputs['RO'], sh.inputs['ME'], 0, 0, None
    elif sh.type == 'GROUP' and sh.node_tree and sh.node_tree.name.split('.')[0] == 'Texture_Shader':
        # Imported finishes supply DI without a separate normal image input.
        di = sh.inputs['DI']
        nm, ap, em, es = Const((0.0, 0.0, 0.0)), Const(1.0), Const((0.0, 0.0, 0.0, 1.0)), Const(0.0)
        rough_s, metal_s, rough_ch, metal_ch, rome = Const(.5), Const(0.0), 0, 0, None
    elif sh.type == 'GROUP' and sh.node_tree and any(k in sh.inputs for k in GROUP_COLOUR):
        # product shader groups other than GLTF_NODE ('Fabric Group': Diffuse, Glossiness, Normal, Falloff
        # on the Mcalister cushions, 2026-11-26): colour and normal only, the rest stays at plain fabric values
        di = next(sh.inputs[k] for k in GROUP_COLOUR if k in sh.inputs)
        nm = sh.inputs['Normal'] if 'Normal' in sh.inputs else Const((0.0, 0.0, 0.0))
        ap, em, es = Const(1.0), Const((0.0, 0.0, 0.0, 1.0)), Const(0.0)
        rough_s = sh.inputs.get('Roughness') or Const(.8)
        metal_s = sh.inputs.get('Metallic') or Const(0.)
        rome = None
    elif sh.type == 'BSDF_PRINCIPLED':
        di, nm, ap = sh.inputs['Base Color'], sh.inputs['Normal'], sh.inputs['Alpha']
        rough_s, metal_s, rough_ch, metal_ch = sh.inputs['Roughness'], sh.inputs['Metallic'], 0, 0
        em, es, rome = sh.inputs['Emission Color'], sh.inputs['Emission Strength'], None
    else:
        return info
    s = source_image(di)
    ev = None if s or not di.is_linked else color_eval.evaluate(di, mat.name, TEX_MAX)
    if s:
        info['color_factor'] = [1, 1, 1]
        lift_dark(info, s[0])
        info['color'], info['mapping'] = save_tex(s[0]), s[2]
    elif ev and ev[0] == 'image':
        # a colour chain on the texture (Hue/Sat, Mix, Color Ramp ...): the evaluated result is the texture
        info['color_factor'] = [1, 1, 1]
        lift_dark(info, ev[1])
        info['color'], info['mapping'] = save_tex(ev[1]), ev[2]
        bpy.data.images.remove(ev[1])
    elif ev:
        info['color_factor'] = ev[1]
        lift_dark(info, None)
    else:
        info['color_factor'] = colour(di)
        lift_dark(info, None)
    s = source_image(nm)
    if s:
        info['normal'] = save_tex(s[0])
        info['mapping'] = info['mapping'] or s[2]
    if rome is not None:
        s = source_image(rome)
        if s:
            info['rome'] = save_tex(s[0])
            info['rome_mapping'] = s[2]
        elif rome.is_linked and rome.links[0].from_node.type == 'COMBINE_COLOR':
            # 52 materials feed ROME from a Combine Color node; the unlinked socket default
            # (0.5, 0.5) was read instead, so they all exported as metal 0.5 / rough 0.5.
            cc = rome.links[0].from_node
            rough_s, metal_s, rome = cc.inputs[1], cc.inputs[2], None
        else:
            info['rough'], info['metal'] = value(rome, 1), value(rome, 2)
    if rome is None:
        info['rough'], info['metal'] = value(rough_s), value(metal_s)
        if rough_s.is_linked or metal_s.is_linked:
            try:
                rough, metal, img, mapping = color_eval.metallic_roughness(rough_s, metal_s, mat.name, TEX_MAX)
            except color_eval.Unsupported as e:
                # a linked socket's own default (0 on Combine Color) is not its value: rough 0 read as a mirror
                print(f'[metallic_roughness] {mat.name}: {e}')
                if rough_s.is_linked:
                    info['rough'] = .5
                if metal_s.is_linked:
                    info['metal'] = 0.0
            else:
                info['rough'], info['metal'] = rough, metal
                if img:
                    info['rome'], info['rome_mapping'] = save_tex(img), mapping
                    bpy.data.images.remove(img)
    s = source_image(ap)
    ap_scale = 1.0
    constant_only = False
    if s is None and ap.is_linked:
        # AP = texture x constants x vertex alpha (lambert1SG.002: x 0.9; glTF-imported glass:
        # baseColor alpha x COLOR_0 alpha x 0.2). The web multiplies the texture by uAlpha.
        r = alpha_product(ap, mat)
        if r is not None:
            s, ap_scale = r
            constant_only = s is None
    if constant_only:   # constants / all-opaque vertex alpha only
        info['alpha'] = ap_scale
        info['blend'] = ap_scale < .8
    elif s:
        info['alpha_tex'] = save_tex(s[0])
        info['alpha_ch'] = 'a' if s[1] == 'Alpha' else 'r'
        info['alpha'] = ap_scale
        # Blend only when the opacity really is partial over a meaningful area.
        c = s[0].copy()
        c.scale(64, 64)
        px = np.empty(len(c.pixels), np.float32)
        c.pixels.foreach_get(px)
        bpy.data.images.remove(c)
        s[0].buffers_free()
        a = px.reshape(-1, 4)[:, 3 if s[1] == 'Alpha' else 0] * ap_scale
        # Engine rule (PBR_shader_001): alpha = ColorRamp(AP) with AP >= 0.8 -> 1,
        # so a door whose AP texture sits at 0.94 is fully opaque.
        info['blend'] = bool(np.percentile(a, 5) < .8)
        if not info['blend']:
            info['alpha_tex'] = None
            info['alpha'] = 1.0
    elif ap.is_linked:
        # a node chain the web cannot evaluate: furn_web reports it (combined_setup bakes an
        # alpha sheet when such a material exists, LM_ALPHA_SHEET=auto)
        info['alpha_unresolved'] = ap.links[0].from_node.type
        info['alpha'] = value(ap)
        info['blend'] = info['alpha'] < .8
    else:
        info['alpha'] = value(ap)
        info['blend'] = info['alpha'] < .8
    info['uv_name'] = None
    for sock in (di, nm):
        if sock.is_linked and sock.links[0].from_node.type == 'TEX_IMAGE':
            vec = sock.links[0].from_node.inputs['Vector']
            n = vec.links[0].from_node if vec.is_linked else None
            while n is not None and n.type == 'MAPPING' and n.inputs['Vector'].is_linked:
                n = n.inputs['Vector'].links[0].from_node
            if n is not None and n.type == 'UVMAP' and n.uv_map:
                info['uv_name'] = n.uv_map
                break
    info['emit_strength'] = value(es) if not es.is_linked else 1.0
    s = source_image(em)
    if s:
        info['emit'] = save_tex(s[0])
        info['emit_color'] = [1, 1, 1]
    else:
        info['emit_color'] = colour(em) if hasattr(em.default_value, '__len__') else [0, 0, 0]
    return info


# ---------------------------------------------------------------- furniture meshes
# bpy.ops.mesh.separate(type='MATERIAL') on the 3.8 M-face mesh took 475 of the 512 s of
# this script (2026-11-17, stage timer); the glTF export itself 8 s. The split is done
# with numpy instead: per material slot the faces, their vertices (remapped), loops, both
# UV layers and the shading (corner) normals are copied into a new mesh.
FAST_SPLIT = os.environ.get('FURN_FAST_SPLIT', '1') == '1'


def split_by_material(src):
    me = src.data
    nf, nl = len(me.polygons), len(me.loops)
    mi = np.empty(nf, np.int32); me.polygons.foreach_get('material_index', mi)
    ls = np.empty(nf, np.int64); me.polygons.foreach_get('loop_start', ls)
    lt = np.empty(nf, np.int64); me.polygons.foreach_get('loop_total', lt)
    lv = np.empty(nl, np.int64); me.loops.foreach_get('vertex_index', lv)
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    cn = np.empty(nl * 3, np.float32); me.corner_normals.foreach_get('vector', cn); cn = cn.reshape(-1, 3)
    uvs = {}
    for layer in me.uv_layers:
        b = np.empty(nl * 2, np.float32); layer.data.foreach_get('uv', b); uvs[layer.name] = b.reshape(-1, 2)
    sharp = np.zeros(nf, bool)
    if 'sharp_face' in me.attributes:
        me.attributes['sharp_face'].data.foreach_get('value', sharp)
    order = np.argsort(mi, kind='stable')
    bounds = np.r_[0, np.cumsum(np.bincount(mi, minlength=len(me.materials)))]
    out = []
    for m in range(len(me.materials)):
        faces = order[bounds[m]:bounds[m + 1]]
        if not len(faces) or me.materials[m].name.split('_')[-2] == '-1':
            continue                 # empty, or instanced placements (furniture_inst.glb): never copied
        # drop faces that use one vertex twice (a decimated piece can leave a few): validate() would remove
        # them after the loops are laid out and the custom normals would no longer line up (1p-kTB62TB6DyX4-mV4jFA)
        cnt = lt[faces]
        ok = np.fromiter((len(set(lv[s:s + c].tolist())) == c for s, c in zip(ls[faces].tolist(), cnt.tolist())),
                         bool, len(faces))
        faces = faces[ok]
        if not len(faces):
            continue
        cnt = lt[faces]
        loops = np.repeat(ls[faces] - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
        used, newv = np.unique(lv[loops], return_inverse=True)
        nm = bpy.data.meshes.new(me.materials[m].name)
        nm.vertices.add(len(used)); nm.vertices.foreach_set('co', co[used].ravel())
        nm.loops.add(len(loops)); nm.loops.foreach_set('vertex_index', newv.astype(np.int32).ravel())
        nm.polygons.add(len(faces))
        nm.polygons.foreach_set('loop_start', np.r_[0, np.cumsum(cnt)[:-1]].astype(np.int32))
        nm.polygons.foreach_set('loop_total', cnt.astype(np.int32))
        for name, b in uvs.items():
            nm.uv_layers.new(name=name).data.foreach_set('uv', b[loops].ravel())
        nm.materials.append(me.materials[m])
        if sharp[faces].any():
            nm.attributes.new('sharp_face', 'BOOLEAN', 'FACE').data.foreach_set('value', sharp[faces])
        nm.update()
        nm.validate(clean_customdata=False)
        if len(nm.loops) == len(loops):
            nm.normals_split_custom_set(cn[loops].tolist())
        else:                      # validate() still removed something: keep its own smooth normals
            print('FURN_WEB normals skipped', me.materials[m].name, len(loops), '->', len(nm.loops), flush=True)
        o = bpy.data.objects.new(me.materials[m].name, nm)
        o.matrix_world = src.matrix_world
        src.users_collection[0].objects.link(o)
        out.append(o)
    return out


def export_space(packed_file):
    """Export material and lightmap UVs from the same scene as this furniture."""
    space = scene.objects.get('Space_Lightmap')
    if space is None:
        raise RuntimeError('The source scene has no Space_Lightmap')
    with bpy.data.libraries.load(packed_file) as (source, loaded):
        if 'Space_Lightmap' not in source.objects:
            raise RuntimeError('The packed scene has no Space_Lightmap')
        loaded.objects = ['Space_Lightmap']
    packed = loaded.objects[0]
    mesh = space.data
    loop_count = len(mesh.loops)
    src_loops, packed_loops = np.empty(loop_count, np.int32), np.empty(loop_count, np.int32)
    mesh.loops.foreach_get('vertex_index', src_loops)
    if len(packed.data.loops) != loop_count:
        raise RuntimeError('Packed space lightmap belongs to a different mesh')
    packed.data.loops.foreach_get('vertex_index', packed_loops)
    if not np.array_equal(src_loops, packed_loops):
        raise RuntimeError('Packed space lightmap belongs to a different mesh')
    lightmap = np.empty(loop_count * 2, np.float32)
    packed.data.uv_layers['SimpleBake'].data.foreach_get('uv', lightmap)
    bpy.data.objects.remove(packed)

    from mathutils import Vector
    world_bounds = [space.matrix_world @ Vector(corner) for corner in space.bound_box]
    corners = np.array([(p.x, p.z, -p.y) for p in world_bounds]) * UNIT
    target = (corners.min(axis=0) + corners.max(axis=0)) / 2
    distance = max(np.linalg.norm(corners - target, axis=1).max(), 1.0)
    camera = {'position': (target + distance * np.array([0.8, 1.9, -1.4])).tolist(),
              'target': target.tolist(), 'fov_deg': 48}

    space = space.copy()
    space.data = mesh.copy()
    scene.collection.objects.link(space)
    mesh = space.data
    original = next(layer for layer in mesh.uv_layers if layer.active_render and layer.name != 'SimpleBake')
    for layer in list(mesh.uv_layers):
        if layer.name not in (original.name, 'SimpleBake'):
            mesh.uv_layers.remove(layer)
    uv = lightmap.reshape(-1, 2)
    starts = np.empty(len(mesh.polygons), np.int64)
    mesh.polygons.foreach_get('loop_start', starts)
    counts = np.diff(np.append(starts, loop_count))
    tiles_xy = np.floor(np.add.reduceat(uv, starts, axis=0) / counts[:, None]).astype(np.int32)
    tiles = 1001 + tiles_xy[:, 0] + 10 * tiles_xy[:, 1]
    uv -= np.repeat(tiles_xy, counts, axis=0)
    if not np.isfinite(uv).all() or uv.min() < -1e-5 or uv.max() > 1.00001:
        raise RuntimeError('Space UVs span multiple tiles within a face')
    mesh.uv_layers['SimpleBake'].data.foreach_set('uv', lightmap)

    materials = [high_material(material) for material in mesh.materials] or [high_material(None)]
    material_ids = np.empty(len(mesh.polygons), np.int32)
    mesh.polygons.foreach_get('material_index', material_ids)
    ceiling = np.empty(len(mesh.polygons), np.int32)
    if (attribute := mesh.attributes.get('bake_ceiling')) is not None:
        attribute.data.foreach_get('value', ceiling)
    else:
        # Older unwraps have no source tags. The height check keeps downward-facing floors visible.
        normals = np.empty((len(mesh.polygons), 3), np.float32)
        mesh.polygons.foreach_get('normal', normals.ravel())
        rot = np.array(space.matrix_world.to_3x3().normalized())
        centres = np.empty_like(normals)
        mesh.polygons.foreach_get('center', centres.ravel())
        wz = centres @ np.array(space.matrix_world.to_3x3())[2] + space.matrix_world.translation.z
        ceiling[:] = ((normals @ rot[2]) < -0.9) & (wz > (wz.min() + wz.max()) / 2)
    face_keys = list(zip(material_ids.tolist(), tiles.tolist(), ceiling.tolist()))
    keys = sorted(set(face_keys))
    key_ids = {key: i for i, key in enumerate(keys)}
    mesh.materials.clear()
    for material_id, tile, ceiling_kind in keys:
        mesh.materials.append(bpy.data.materials.new(f'Space_{material_id}_{tile}_{ceiling_kind}'))
    mesh.polygons.foreach_set('material_index', [key_ids[k] for k in face_keys])
    mesh.update()

    parts = split_by_material(space)
    entries = []
    bpy.ops.object.select_all(action='DESELECT')
    for part in parts:
        material_id, tile, ceiling_kind = map(int, part.data.materials[0].name.split('_')[-3:])
        material = materials[material_id]
        suffix = ('', '_c', '_ce')[ceiling_kind]
        part.name = part.data.name = f'space_m{material_id}_t{tile}{suffix}'
        part.data.materials.clear()
        part.location *= UNIT
        part.scale *= UNIT
        part.select_set(True)
        # rough / metal / rome: the finish's own roughness (Render_structure RO map or value). Without them the
        # viewer gave every floor and wall one global roughness (0.3): a matte 0.5 floor read as glossy (BDCG 2026-12-04).
        entries.append({'name': part.name, 'tile': tile, 'ceiling': bool(ceiling_kind),
                        'ceiling_double_sided': ceiling_kind == 2, 'color': material['color'],
                        'color_factor': material['color_factor'], 'normal': material['normal'],
                        'mapping': material['mapping'], 'color_repeat': True,
                        'rough': material['rough'], 'metal': material['metal'], 'rome': material['rome'],
                        'rome_mapping': material.get('rome_mapping', material['mapping'])})

    bpy.ops.export_scene.gltf(filepath=str(web / 'space.glb'), export_format='GLB', use_selection=True,
                              export_materials='PLACEHOLDER', export_texcoords=True, export_normals=True,
                              export_animations=False, export_cameras=False, export_lights=False, export_apply=False)
    for part in [space, *parts]:
        bpy.data.objects.remove(part, do_unlink=True)
    return {'model': 'space.glb', 'meshes': entries, 'camera': camera,
            'merge': {'shadow_curve_lut': [n / 255 for n in range(256)]}}


packed_space = os.environ.get('WEB_PACKED_SPACE')
scene_manifest = export_space(packed_space) if packed_space else None
mem('space exported')


meshes, exported = [], []
inst_manifest = None
for obj_name, prefix in OBJECTS.items():
    furn = bpy.data.objects.get(obj_name)
    if furn is None:
        continue
    me = furn.data
    uv = np.empty(len(me.loops) * 2, dtype=np.float32)
    me.uv_layers['SimpleBake'].data.foreach_get('uv', uv)
    uv = uv.reshape(-1, 2)
    starts = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get('loop_start', starts)
    # UDIM grid: 10 tiles per row (1001-1010, then 1011-1020 one row up).
    tu = np.floor(uv[starts, 0]).astype(np.int64)
    tv = np.floor(uv[starts, 1]).astype(np.int64)
    face_tile = tu + 10 * tv
    per_loop = np.diff(np.append(starts, len(me.loops)))
    uv[:, 0] -= np.repeat(tu, per_loop)
    uv[:, 1] -= np.repeat(tv, per_loop)
    me.uv_layers['SimpleBake'].data.foreach_set('uv', uv.ravel())
    # TEXCOORD_0 = the render (original) UV, TEXCOORD_1 = lightmap UV. A material
    # that samples another UV map by name (UV Map node, e.g. UVMap.001) gets that
    # map copied in for its own faces.
    mat_index = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get('material_index', mat_index)
    src_mats = list(me.materials)
    high = {i: high_material(m) for i, m in enumerate(src_mats)} if HIGH else {}
    render_uv = next((l for l in me.uv_layers if l.active_render and l.name != 'SimpleBake'),
                     next((l for l in me.uv_layers if l.name != 'SimpleBake'), None))
    orig = np.zeros(len(me.loops) * 2, dtype=np.float32)
    if render_uv is not None:
        render_uv.data.foreach_get('uv', orig)
    orig = orig.reshape(-1, 2)
    loop_mat = np.repeat(mat_index, np.diff(np.append(starts, len(me.loops))))
    for i, h in high.items():
        name = h.get('uv_name')
        if name and name in me.uv_layers and (render_uv is None or name != render_uv.name):
            other = np.zeros(len(me.loops) * 2, dtype=np.float32)
            me.uv_layers[name].data.foreach_get('uv', other)
            sel = loop_mat == i
            orig[sel] = other.reshape(-1, 2)[sel]
    if HIGH:
        split_opaque_faces(me, mat_index, starts, orig, high)
    # repeated products -> furniture_inst.glb (furn_inst.py); their faces leave the joined mesh below
    inst_drop, inst_manifest = (None, None)
    if HIGH:
        import furn_inst
        inst_drop, inst_manifest = furn_inst.extract(
            me, uv, face_tile, mat_index, orig, high, UNIT, web, prefix,
            float(os.environ.get('EB_TILE_PX', '4096')), float(os.environ.get('EB_LM_UV_INSET_PX', '0') or 0))
        if inst_manifest:
            mat_index = np.where(inst_drop, -1, mat_index).astype(np.int32)
            print('FURN_INST', json.dumps(inst_manifest['stats']), flush=True)
        mem(f'{prefix} instances')
    for l in list(me.uv_layers):
        me.uv_layers.remove(l)
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', orig.ravel())
    me.uv_layers.new(name='Lightmap').data.foreach_set('uv', uv.ravel())
    keys = sorted(set(zip(mat_index.tolist(), face_tile.tolist())))
    key_index = {k: i for i, k in enumerate(keys)}
    me.materials.clear()
    for k in keys:
        me.materials.append(bpy.data.materials.new(f'{prefix}_{k[0]}_{k[1]}'))
    me.polygons.foreach_set('material_index', np.array([key_index[k] for k in zip(mat_index.tolist(), face_tile.tolist())],
                                                       dtype=np.int32))
    me.update()
    del uv, orig, loop_mat
    for img in bpy.data.images:              # anything else decoded on the way (environment, alpha checks)
        if img.has_data:
            img.buffers_free()
    mem(f'{prefix} uv + materials')
    if FAST_SPLIT:
        split = split_by_material(furn)
    else:
        bpy.ops.object.select_all(action='DESELECT')
        furn.select_set(True)
        bpy.context.view_layer.objects.active = furn
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.separate(type='MATERIAL')
        bpy.ops.object.mode_set(mode='OBJECT')
        split = list(bpy.context.selected_objects)
    # the parts hold a full copy of the mesh: the merged source is not exported, free it before the glTF export
    if split and furn not in split:
        bpy.data.objects.remove(furn)
        bpy.data.meshes.remove(me)
    mem(f'{prefix} split')
    for o in list(split):
        key_name = o.data.materials[o.data.polygons[0].material_index].name
        mi, ti = map(int, key_name.split('_')[-2:])
        if mi < 0:                                   # instanced placements: exported in furniture_inst.glb
            split.remove(o)
            m = o.data
            bpy.data.objects.remove(o)
            bpy.data.meshes.remove(m)
            continue
        tile = 1001 + ti
        o.name = o.data.name = f'{prefix}_m{mi}_t{tile}'
        o.data.materials.clear()
        o.scale = [s * UNIT for s in o.scale]
        o.location = o.location * UNIT
        exported.append(o)
        if HIGH:
            entry = {'name': o.name, 'tile': tile, 'material': prefix, 'high': high[mi],
                     'light': f'lm/{prefix}_light.{tile}.png', 'shadow': f'lm/{prefix}_shadow.{tile}.png',
                     'opacity': f'lm/{prefix}_alpha.{tile}.png', 'lamp': f'lm/{prefix}_lamp.{tile}.png',
                     'ao': f'lm/{prefix}_ao.{tile}.png'}
            meshes.append(entry)
            continue
        entry = {'name': o.name, 'tile': tile, 'material': prefix, 'color': f'lm/{prefix}_albedo.{tile}.png',
                 'normal': None, 'mapping': None, 'color_factor': [1, 1, 1], 'color_repeat': False,
                 'light': f'lm/{prefix}_light.{tile}.png', 'shadow': f'lm/{prefix}_shadow.{tile}.png',
                 'emit': f'lm/{prefix}_emit.{tile}.png', 'lamp': f'lm/{prefix}_lamp.{tile}.png'}
        if prefix == 'furnsp':
            entry['special'] = True
            entry['rome'] = f'lm/{prefix}_rome.{tile}.png'
        meshes.append(entry)
bpy.ops.object.select_all(action='DESELECT')
for o in exported:
    o.select_set(True)
glb = web / ('furniture_high.glb' if HIGH else 'furniture.glb')
mem('before export')
bpy.ops.export_scene.gltf(filepath=str(glb), export_format='GLB', use_selection=True,
                          export_materials='PLACEHOLDER', export_texcoords=True, export_normals=True,
                          export_tangents=False, export_animations=False, export_cameras=False,
                          export_lights=False, export_apply=False)
mem('furniture exported')


# ---------------------------------------------------------------- wall-gap strips
filters = [o for o in scene.objects if o.type == 'MESH' and (
    'edge_filter' in o.name or 'side-filter' in o.name or o.name.startswith(('wall-floor', 'wall-ceiling')))]
fl = []
dg = bpy.context.evaluated_depsgraph_get()
for o in filters:
    m = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
    m.transform(o.matrix_world)
    m.transform(__import__('mathutils').Matrix.Scale(UNIT, 4))
    m.materials.clear()
    n = bpy.data.objects.new('filter_' + o.name[:40], m)
    scene.collection.objects.link(n)
    fl.append(n)
bpy.ops.object.select_all(action='DESELECT')
for n in fl:
    n.select_set(True)
if fl:
    bpy.ops.export_scene.gltf(filepath=str(web / 'filters.glb'), export_format='GLB', use_selection=True,
                              export_materials='NONE', export_texcoords=False, export_normals=True,
                              export_animations=False, export_cameras=False, export_lights=False, export_apply=False)

manifest_path = web / 'manifest.json'
manifest = scene_manifest if scene_manifest is not None else json.loads(manifest_path.read_text())
if HIGH:
    # low (one baked sheet) is dropped: high is the furniture model.
    manifest.pop('furniture', None)
    manifest['furniture_high'] = {'model': glb.name, 'meshes': sorted(meshes, key=lambda m: m['name'])}
    if MATERIAL_WARNINGS:
        manifest['furniture_high']['material_warnings'] = MATERIAL_WARNINGS
    if inst_manifest:
        manifest['furniture_inst'] = inst_manifest
    else:
        manifest.pop('furniture_inst', None)
        (web / 'furniture_inst.glb').unlink(missing_ok=True)
else:
    manifest['furniture'] = {'model': 'furniture.glb', 'meshes': sorted(meshes, key=lambda m: m['name'])}
if not packed_space:
    manifest['env'] = env
manifest['filters'] = {'model': 'filters.glb', 'color': '#444444', 'count': len(fl)} if fl else None
manifest_path.write_text(json.dumps(manifest, indent=1))
print('FURN_WEB done meshes', len(meshes), 'faces', sum(len(o.data.polygons) for o in exported),
      'glb MB', round(glb.stat().st_size / 1e6, 1), 'high textures', len(saved_tex),
      'tex MB', round(sum(p.stat().st_size for p in TEX.iterdir()) / 1e6, 1), 'filters', len(fl), flush=True)
