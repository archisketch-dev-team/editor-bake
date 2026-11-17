"""Turn baked space lightmap EXR tiles into editor sheets and render a check preview.

light  -> lightmap_light.<tile>.png  : 0.5 * irradiance / room median (overlay, 0.5 = no change)
shadow -> lightmap_shadow.<tile>.png : AO 0..1 (multiply)
Preview: space surfaces unlit = 0.8 grey x shadow, overlay light; furniture hidden.
"""
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

work, out = map(Path, sys.argv[sys.argv.index('--') + 1:])
t0 = time.perf_counter()
TILES = range(1001, 1009)


def load(path):
    img = bpy.data.images.load(str(path), check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(-1, 4)[:, :3], (w, h)


def save(name, rgb, size):
    img = bpy.data.images.new(name, size[0], size[1], alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    if rgb.ndim == 1:
        rgb = np.repeat(rgb[:, None], 3, 1)
    rgba = np.ones((rgb.shape[0], 4), dtype=np.float32)
    rgba[:, :3] = np.clip(rgb, 0, 1)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(out / (name + '.png'))
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)


light, shadow, ao, edge, size = {}, {}, {}, {}, None
for t in TILES:
    light[t], size = load(out / f'space_light.{t}.exr')
    s, _ = load(out / f'space_shadow.{t}.exr')   # direct light, furniture casting
    ns_path = out / f'space_shadowns.{t}.exr'
    if ns_path.exists():
        ns, _ = load(ns_path)                     # direct light, furniture casting nothing
        d, dn = s.mean(1), ns.mean(1)
        shadow[t] = np.where(dn > 1e-4, np.clip(d / np.maximum(dn, 1e-4), 0, 1), 1.0)
    else:
        shadow[t] = s.mean(1)                     # old SHADOW bake (light visibility)
    ae_path = out / f'space_aoedge.{t}.exr'
    if ae_path.exists():                          # merged pass: R = contact AO, G = edge
        ae, _ = load(ae_path)
        ao[t] = ae[:, 0]
        edge[t] = ae[:, 1]
    else:
        a, _ = load(out / f'space_ao.{t}.exr')   # short contact AO
        ao[t] = a.mean(1)
        ep = out / f'space_edge.{t}.exr'
        edge[t] = load(ep)[0].mean(1) if ep.exists() else None
# a texel is covered when any face baked into it (a fully shadowed texel reads 0 in
# the SHADOW sheet, so coverage comes from AO / light as well)
covered = {t: (ao[t] > 1e-3) | (light[t].mean(1) > 1e-6) for t in TILES}
all_light = np.concatenate([light[t].mean(1)[covered[t]] for t in TILES])
ref = float(np.median(all_light))
# Wall noise left after the denoiser: despeckle + masked blur on the texels the faces
# really cover (bake margin excluded, so nothing crosses into another UV island), then
# the margin is re-filled from the cleaned values.
sys.path.insert(0, '/mnt/c/Users/archi/.kiro/crew/scratch')
import lm_clean  # noqa: E402
import os  # noqa: E402
BLUR_LIGHT = int(os.environ.get('LM_SPACE_BLUR_LIGHT', 3))
BLUR_SHADOW = int(os.environ.get('LM_SPACE_BLUR_SHADOW', 4))
true_cov = lm_clean.coverage('Space_Lightmap', work / 'space_unwrap.blend', 'SimpleBake', size)
despeckled = {}
shade_factor, SP = lm_clean.shade_factor, lm_clean.SHADE


def save_rgba(name, rgba, size):
    img = bpy.data.images.new(name, size[0], size[1], alpha=True)
    img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(np.clip(rgba, 0, 1).astype(np.float32).ravel())
    img.filepath_raw = str(out / (name + '.png'))
    img.file_format = 'PNG'
    img.save()
    bpy.data.images.remove(img)
for t in TILES:
    m = true_cov.get(t, covered[t]) & covered[t]
    lt, n1 = lm_clean.clean(light[t], m, size, BLUR_LIGHT)
    sa, n2 = lm_clean.clean(np.stack([shadow[t], ao[t]], 1), m, size, BLUR_SHADOW)
    f = lm_clean.fill(np.concatenate([lt, sa], 1), m, size)
    light[t] = np.where(covered[t][:, None], f[:, :3], light[t])
    shadow[t] = np.where(covered[t], f[:, 3], shadow[t])
    ao[t] = np.where(covered[t], f[:, 4], ao[t])
    despeckled[t] = [n1, n2]
stats = {'median_irradiance': ref, 'size': size, 'tiles': {}, 'despeckled': despeckled}
for t in TILES:
    # Reinhard on brightness, colour kept: median irradiance -> 0.5, bright areas
    # roll off toward 1 instead of clipping; the light's own colour stays.
    lum = light[t].mean(1)
    ln = light[t] / (lum + ref)[:, None]
    save(f'lightmap_light.{t}', ln, size)
    save(f'lightmap_shadow.{t}', shadow[t], size)
    save(f'lightmap_ao.{t}', ao[t], size)
    if edge.get(t) is not None:
        save(f'lightmap_edge.{t}', edge[t], size)
    # ONE sheet with the viewer's current mix baked in (shade_params.json): RGB =
    # sqrt(F / SHADE_SCALE), F = light x shadow x AO factors, A = 1 - edge x gain
    # (edge in A directly left A = 0 almost everywhere and the browser dropped the RGB
    # of those texels: walls came out black). Edge capped at 0.8 so A stays >= 0.2.
    sh = shade_factor(ln, shadow[t], ao[t], np.ones(len(ao[t])))
    e_ = np.clip((edge[t] if edge.get(t) is not None else np.zeros(len(ao[t]))) * SP['edge_gain'], 0, 0.8)
    save_rgba(f'lightmap_shade.{t}', np.concatenate([sh, 1 - e_[:, None]], 1), size)
    c = covered[t]
    # how much colour the light carries: mean chroma (max - min channel) on covered texels
    stats.setdefault('light_chroma', {})[t] = round(float((ln[c].max(1) - ln[c].min(1)).mean()), 4)
    stats.setdefault('light_rgb_mean', {})[t] = [round(float(v), 3) for v in ln[c].mean(0)]
    stats['tiles'][t] = {'covered': round(float(c.mean()), 3),
                         'light_p50': round(float(np.median(ln.mean(1)[c])), 3),
                         'light_clipped': round(float((ln[c].max(1) >= 1).mean()), 4),
                         'shadow_mean': round(float(shadow[t][c].mean()), 3),
                         'ao_mean': round(float(ao[t][c].mean()), 3)}
stats['sheets_seconds'] = round(time.perf_counter() - t0, 1)
print('SPACE_POST sheets', stats['sheets_seconds'], flush=True)

bpy.ops.wm.open_mainfile(filepath=str(work / 'space_baked.blend'))
scene = bpy.data.scenes['Scene']
space = bpy.data.objects['Space_Lightmap']
for o in scene.objects:
    if o.type == 'MESH' and o != space:
        o.hide_render = True


def tiled(stem):
    img = bpy.data.images.load(str(out / f'{stem}.1001.png'), check_existing=False)
    img.source = 'TILED'
    img.colorspace_settings.name = 'Non-Color'
    img.reload()
    return img


mat = bpy.data.materials.new('Lightmap_Check')
tree = mat.node_tree
tree.nodes.clear()
outn = tree.nodes.new('ShaderNodeOutputMaterial')
uvn = tree.nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'SimpleBake'
sh = tree.nodes.new('ShaderNodeTexImage'); sh.image = tiled('lightmap_shadow')
li = tree.nodes.new('ShaderNodeTexImage'); li.image = tiled('lightmap_light')
for n in (sh, li):
    tree.links.new(uvn.outputs['UV'], n.inputs['Vector'])
def sock(sockets, identifier):
    return next(s for s in sockets if s.identifier == identifier)


mul = tree.nodes.new('ShaderNodeMix'); mul.data_type = 'RGBA'; mul.blend_type = 'MULTIPLY'
sock(mul.inputs, 'Factor_Float').default_value = 1
sock(mul.inputs, 'A_Color').default_value = (.8, .8, .8, 1)
tree.links.new(sh.outputs['Color'], sock(mul.inputs, 'B_Color'))
ov = tree.nodes.new('ShaderNodeMix'); ov.data_type = 'RGBA'; ov.blend_type = 'OVERLAY'
sock(ov.inputs, 'Factor_Float').default_value = 1
tree.links.new(sock(mul.outputs, 'Result_Color'), sock(ov.inputs, 'A_Color'))
tree.links.new(li.outputs['Color'], sock(ov.inputs, 'B_Color'))
em = tree.nodes.new('ShaderNodeEmission')
tree.links.new(sock(ov.outputs, 'Result_Color'), em.inputs['Color'])
tree.links.new(em.outputs['Emission'], outn.inputs['Surface'])
space.data.materials.clear()
space.data.materials.append(mat)
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'CUDA'
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == 'CUDA'
scene.cycles.device = 'GPU'
scene.cycles.samples = 16
scene.cycles.use_denoising = False
scene.view_settings.view_transform = 'Standard'
scene.render.resolution_percentage = 50
# test.blend's compositor has File Output nodes writing elsewhere; keep it off.
scene.render.use_compositing = False
scene.render.filepath = str(out / 'preview_space_lightmap.png')
bpy.ops.render.render(write_still=True, scene=scene.name)
stats['total_seconds'] = round(time.perf_counter() - t0, 1)
(out / 'report_post.json').write_text(json.dumps(stats, indent=1))
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'space_lightmap_check.blend'))
print('SPACE_POST done', stats['total_seconds'], flush=True)
