"""Denoise baked EXR tiles in a separate Blender process while the next pass bakes.

GPU denoise is not available here: the GPU compositor needs an EGL/OpenGL context and the
headless WSL Blender fails with EGL_BAD_MATCH (default and Vulkan backends, dn_probe.sh).
CPU OIDN takes ~0.45 s per 1K tile, but per pass it sat on the critical path (~15 s x 7
furniture passes). Here the GPU keeps baking while a CPU worker denoises the last pass.

submit(imgs): tile paths of the baked images -> worker process (same SimpleBake
compositor_denoise scene, same file settings). wait_all() before the run ends.
Run as worker: blender -b --python async_denoise.py -- <depth> <mode> <codec> <exr>...
"""
import os
import subprocess
import sys
import time

MAX_RUNNING = int(os.environ.get('LM_DENOISE_WORKERS', 2))
SB = '/home/archi/bake-20261110/blend_a4299cd16fdd461a88d1d49b20a875a0/simplebake/SimpleBake'
_running = []
# LM_DENOISE_BACKEND: wingpu (Windows Blender, GPU compositor) | cpu (WSL Blender, CPU)
BACKEND = os.environ.get('LM_DENOISE_BACKEND', 'wingpu')
WIN_BLENDER = '/mnt/c/Program Files/Blender Foundation/Blender 5.2/blender.exe'
GPU_SCRIPT = '/mnt/c/Users/archi/.kiro/crew/scratch/gpu_dn_win.py'
# UV coverage per bake object (lm_clean.coverage cache) for the optional gap pre-fill before
# OIDN (gpu_dn_win.py DN_COVER). Measured on the space, c32: light nRMSE 0.0525 -> 0.0611
# with the pre-fill and 9x slower, so it is OFF (empty map); LM_DN_PREFILL=1 turns it on.
COVER_FILES = {'space': '/home/archi/bake-20261110/space/space_unwrap.cov_Space_Lightmap_1024.npz',
               'furnhi': '/home/archi/bake-20261110/furn/furn_unwrap_high.cov_Furniture_High_1024.npz'} \
    if os.environ.get('LM_DN_PREFILL') == '1' else {}
if BACKEND == 'wingpu' and not os.path.exists(WIN_BLENDER):
    BACKEND = 'cpu'


def win(p):
    """/mnt/d/a/b -> D:\\a\\b"""
    p = os.path.normpath(os.path.abspath(str(p)))   # SimpleBake paths are '//../../mnt/d/...'
    if p.startswith('/mnt/') and len(p) > 6:
        return p[5].upper() + ':\\' + p[7:].replace('/', '\\')
    raise ValueError(f'not on a Windows drive: {p}')


def submit(imgs, log=print):
    import bpy
    paths = []
    for img in imgs:
        ext = bpy.path.abspath(img.filepath)
        paths += [ext.replace('<UDIM>', str(t.number)) for t in img.tiles]
        img['SB_denoised'] = True
    if not paths:
        return
    while len([p for p in _running if p[0].poll() is None]) >= MAX_RUNNING:
        time.sleep(0.2)
    img = imgs[0]
    if BACKEND == 'wingpu':
        # Windows Blender (has a GPU/GL context) runs the compositor Denoise on the GPU;
        # headless WSL Blender cannot (EGL_BAD_MATCH). Files live on D:, both sides read them.
        lst = paths[0] + '.dnlist'
        with open(lst, 'w', encoding='utf-8') as f:
            f.write('\n'.join(win(p) for p in paths))
        cmd = [WIN_BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python', win(GPU_SCRIPT), '--', 'GPU', '@' + win(lst)]
        env = dict(os.environ)
        cov = COVER_FILES.get(img.name.split('_')[0])
        if cov and os.path.exists(cov):
            env['DN_COVER'] = '\\\\wsl.localhost\\Ubuntu-22.04' + cov.replace('/', '\\')
            env['WSLENV'] = (env.get('WSLENV', '') + ':DN_COVER/w').strip(':')
        _running.append((subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env), time.perf_counter(), paths[0]))
        return
    cmd = [bpy.app.binary_path, '-b', '--factory-startup', '--python', __file__, '--',
           str(img.get('SB_bit_depth', '32')), str(img.get('SB_channels', 'RGB')), str(img.get('SB_exr_codec', 'ZIP'))] + paths
    _running.append((subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE), time.perf_counter(), paths[0]))


def wait_all():
    t = time.perf_counter()
    bad = []
    for p, t0, first in _running:
        _, err = p.communicate()
        if p.returncode:
            bad.append((first, err.decode(errors='replace')[-400:]))
        if os.path.exists(first + '.dnlist'):
            os.remove(first + '.dnlist')
    _running.clear()
    if bad:
        raise RuntimeError(f'async denoise failed: {bad[:2]}')
    return round(time.perf_counter() - t, 1)


if __name__ == '__main__' and '--' in sys.argv:
    import bpy
    depth, mode, codec, *paths = sys.argv[sys.argv.index('--') + 1:]
    bpy.ops.wm.append(filename='compositor_denoise', directory=SB + '/resources/denoise.blend/Scene/')
    s = bpy.data.scenes['compositor_denoise']
    s.render.compositor_device = 'CPU'
    i_node = next(n for n in s.compositing_node_group.nodes if n.label == 'image')
    s.render.image_settings.file_format = 'OPEN_EXR'
    s.render.image_settings.color_depth = depth
    s.render.image_settings.color_mode = mode
    s.render.image_settings.exr_codec = codec
    s.view_settings.view_transform = 'Standard'
    for p in paths:
        tile = bpy.data.images.load(p)
        s.render.resolution_x, s.render.resolution_y = tile.size[0], tile.size[1]
        i_node.image = tile
        bpy.ops.render.render(use_viewport=False, scene=s.name)
        os.remove(p)
        bpy.data.images['Render Result'].save_render(p, scene=s)
        bpy.data.images.remove(tile)
