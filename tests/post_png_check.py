"""Checks of the Blender-free post / png path. Run by tests/test_post_png_no_blender.py with the Python that ships in
the Blender folder (numpy, OpenEXR, OpenImageIO, PyOpenColorIO):  python3.13 post_png_check.py <work_dir> [<blender>]
With a Blender binary the same inputs also go through the old `blender -b` scripts and the results are compared."""
import os, subprocess, sys
import numpy as np
import OpenEXR
import OpenImageIO as oiio
import PyOpenColorIO as OCIO

PIPE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pipeline')
work = sys.argv[1]
blender = sys.argv[2] if len(sys.argv) > 2 else None
N = 64


def write_raw(path, rgb, cov):
    px = np.concatenate([rgb, cov[..., None]], 2).astype(np.float16)
    OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGBA': px}).write(path)


def read_rgb(path):
    return OpenEXR.File(path).channels()['RGB'].pixels


def sheets():
    """front (tile 1001) lit on the left half, back (tile 1004) lit on the right half and brighter where both are lit;
    a written texel at exactly 0 inside the front half; the rest never written (alpha 0)"""
    rng = np.random.default_rng(7)
    f = np.zeros((N, N, 3), np.float32); fc = np.zeros((N, N), np.float32)
    b = np.zeros((N, N, 3), np.float32); bc = np.zeros((N, N), np.float32)
    f[8:56, 4:40] = rng.uniform(.1, 1, (48, 36, 3)); fc[8:56, 4:40] = 1
    b[8:56, 24:60] = rng.uniform(1, 3, (48, 36, 3)); bc[8:56, 24:60] = 1
    f[20, 10] = 0                                            # written at 0 (buried sample point)
    return f, fc, b, bc


def run_post(py_cmd, out):
    env = dict(os.environ, LM_ZERO='fill', LM_ALPHA_COVERAGE='1')
    os.makedirs(out, exist_ok=True)
    subprocess.run(py_cmd + [os.path.join(PIPE, 'combined_post.py'), '--', os.path.join(work, 'raw'), out, 'S', '3'],
                   check=True, env=env, capture_output=True)
    return read_rgb(os.path.join(out, 'S.1001.exr'))


def srgb_to_linear(x):
    cfg = OCIO.Config.CreateFromFile(os.path.join(sys.prefix, '..', 'datafiles', 'colormanagement', 'config.ocio'))
    x = np.ascontiguousarray(x, dtype=np.float32).copy()
    cfg.getProcessor('sRGB', 'Linear Rec.709').getDefaultCPUProcessor().applyRGB(x)
    return x


os.makedirs(os.path.join(work, 'raw'), exist_ok=True)
f, fc, b, bc = sheets()
write_raw(os.path.join(work, 'raw', 'S.1001.exr'), f, fc)
write_raw(os.path.join(work, 'raw', 'S.1031.exr'), b, bc)        # 1001 + 10 * 3 rows: the flipped copy of tile 1001

new = run_post([sys.executable], os.path.join(work, 'post_new'))
assert new.shape == (N, N, 3) and new.dtype == np.float32
lin = srgb_to_linear(new)                                         # the sheets are written sRGB-encoded, as Blender did

# 1. the side with the brighter 3x3 mean wins: the back is much brighter where both are written
both = (fc > 0) & (bc > 0)
inner = both.copy(); inner[[0, -1]] = inner[:, [0, -1]] = False
rows, cols = np.nonzero(inner)
assert len(rows) > 100
assert np.allclose(lin[rows, cols], b[rows, cols].astype(np.float16).astype(np.float32), rtol=2e-3, atol=2e-3)
# 2. front-only texels keep their baked value
only_f = (fc > 0) & (bc == 0) & (f.max(2) > 0)
assert np.allclose(lin[only_f], f[only_f].astype(np.float16).astype(np.float32), rtol=2e-3, atol=2e-3)
# 3. the written 0 and every never written texel are filled (no black left), filled from written neighbours
assert (lin.max(2) > 0).all(), 'unfilled texels left'
assert lin[20, 10].max() > 0
# 4. header: the sRGB interop id Blender wrote and reads back
assert OpenEXR.File(os.path.join(work, 'post_new', 'S.1001.exr')).header()['colorInteropID'] == 'srgb_rec709_display'

# 5. png: AgX 'AgX - High Contrast', 8 bit RGB; black stays dark, a grey ramp rises monotonically
ramp = np.tile(np.geomspace(1e-3, 8, N, dtype=np.float32)[None, :, None], (N, 1, 3))
OpenEXR.File({'compression': OpenEXR.NO_COMPRESSION, 'type': OpenEXR.scanlineimage},
             {'RGB': np.ascontiguousarray(ramp)}).write(os.path.join(work, 'ramp.exr'))
subprocess.run([sys.executable, os.path.join(PIPE, 'exr_to_agx_png.py'), '--', os.path.join(work, 'png_new'),
                os.path.join(work, 'ramp.exr')], check=True, capture_output=True)
img = oiio.ImageBuf(os.path.join(work, 'png_new', 'ramp.png'))
assert img.spec().nchannels == 3 and img.spec().format == oiio.UINT8
g = img.get_pixels(oiio.UINT8)[0, :, 0].astype(int)
assert g[0] < 40 and g[-1] > 200 and (np.diff(g) >= 0).all(), g

# 6. with Blender: identical to the old `blender -b` scripts (EXR bit for bit, PNG within 1 of 255)
if blender:
    bl = [blender, '-b', '--factory-startup', '--python-exit-code', '1', '--python']
    old = run_post(bl, os.path.join(work, 'post_old'))
    assert np.array_equal(old, new), float(np.abs(old - new).max())
    subprocess.run(bl + [os.path.join(PIPE, 'exr_to_agx_png.py'), '--', os.path.join(work, 'png_old'),
                         os.path.join(work, 'post_old', 'S.1001.exr')], check=True, capture_output=True)
    subprocess.run([sys.executable, os.path.join(PIPE, 'exr_to_agx_png.py'), '--', os.path.join(work, 'png_new'),
                    os.path.join(work, 'post_new', 'S.1001.exr')], check=True, capture_output=True)
    a = oiio.ImageBuf(os.path.join(work, 'png_old', 'S.1001.png')).get_pixels(oiio.UINT8).astype(int)
    c = oiio.ImageBuf(os.path.join(work, 'png_new', 'S.1001.png')).get_pixels(oiio.UINT8).astype(int)
    d = np.abs(a - c)
    assert d.max() <= 1 and (d > 1).mean() == 0, (d.max(), (d > 1).mean())
print('OK')
