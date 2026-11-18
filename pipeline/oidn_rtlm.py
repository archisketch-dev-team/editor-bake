"""Denoise baked lightmap EXR tiles in place with Intel Open Image Denoise's RTLightmap filter
(the lightmap-trained model; Blender's compositor Denoise node only runs the generic RT filter).
Run: blender -b --factory-startup --python oidn_rtlm.py -- <oidnDenoise> <exr> [<exr> ...]
oidnDenoise: OIDN 2.x CLI (https://www.openimagedenoise.org), CPU device. Input is the filled linear EXR,
not the AgX PNG. Measured on the lp1 space sheet: narrow wall strips 0.094 -> 0.011 relative texel noise
(generic RT: 0.094), big walls 0.0047 -> 0.0042, shading edge contrast kept 94 %; 4.6 s for a 4096 sheet."""
import bpy, sys, os, subprocess, time, json
import numpy as np

args = sys.argv[sys.argv.index('--') + 1:]
exe, paths = args[0], args[1:]
t0 = time.perf_counter()
info = []
for p in paths:
    im = bpy.data.images.load(p); w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im)
    rgb = np.ascontiguousarray(a.reshape(h, w, 4)[..., :3])
    src, dst = p + '.in.pfm', p + '.out.pfm'
    with open(src, 'wb') as f:                                   # PFM rows bottom to top = Blender order
        f.write(f'PF\n{w} {h}\n-1.0\n'.encode()); f.write(rgb.astype('<f4').tobytes())
    tf = time.perf_counter()
    r = subprocess.run([exe, '-d', os.environ.get('OIDN_DEVICE', 'cpu'), '-f', 'RTLightmap', '--hdr', src, '-o', dst], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(dst):
        raise SystemExit(f'oidnDenoise failed on {p}: {r.stdout[-400:]} {r.stderr[-400:]}')
    with open(dst, 'rb') as f:
        f.readline(); f.readline(); f.readline()
        d = np.frombuffer(f.read(), '<f4').reshape(h, w, 3)
    os.remove(src); os.remove(dst)
    out = bpy.data.images.new('o', w, h, float_buffer=True)
    out.pixels.foreach_set(np.concatenate([d, np.ones((h, w, 1), np.float32)], 2).ravel())
    s = bpy.context.scene; fm = s.render.image_settings
    fm.file_format = 'OPEN_EXR'; fm.color_depth = '32'; fm.color_mode = 'RGB'; fm.exr_codec = 'ZIP'
    out.save_render(p + '.dn.exr', scene=s); bpy.data.images.remove(out)
    os.replace(p + '.dn.exr', p)
    info.append([os.path.basename(p), round(time.perf_counter() - tf, 1)])
print('OIDN_RTLM', json.dumps({'tiles': info, 'sec': round(time.perf_counter() - t0, 1)}), flush=True)
