"""post (combined_post.py) and png (exr_to_agx_png.py) without starting Blender: they run in the Python bundled in the
Blender folder. The checks live in post_png_check.py (they need numpy / OpenEXR / OpenImageIO / PyOpenColorIO, which
only that Python is guaranteed to have)."""
import glob
import os
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def bundled_python():
    p = os.environ.get('EB_POST_PYTHON')
    if p:
        return p
    for blender in filter(None, (os.environ.get('EB_BLENDER'), str(Path.home() / 'blender/blender-5.3.0-linux-x64/blender'))):
        found = sorted(glob.glob(os.path.join(os.path.dirname(os.path.realpath(blender)), '*/python/bin/python3.[0-9]*')))
        if found:
            return found[0]
    return None


def blender_binary():
    for blender in filter(None, (os.environ.get('EB_BLENDER'), str(Path.home() / 'blender/blender-5.3.0-linux-x64/blender'))):
        if os.path.exists(blender):
            return blender
    return None


def test_post_and_png_without_blender(tmp_path):
    py = bundled_python()
    if not py or subprocess.run([py, '-c', 'import numpy, OpenEXR, OpenImageIO, PyOpenColorIO']).returncode:
        pytest.skip('Blender-bundled Python with numpy / OpenEXR / OpenImageIO / PyOpenColorIO not found')
    cmd = [py, str(HERE / 'post_png_check.py'), str(tmp_path)]
    if blender_binary() and not os.environ.get('EB_SKIP_BLENDER_COMPARE'):
        cmd.append(blender_binary())
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip().endswith('OK'), r.stdout + r.stderr
