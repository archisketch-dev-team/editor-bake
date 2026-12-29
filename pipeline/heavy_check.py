"""Draw a heavy model and its reduced render copy from the same three views and say whether the copy may be used.

  blender -b --factory-startup --python-exit-code 1 --python heavy_check.py -- source.glb copy.glb

Prints 'CHECK {"ok": bool, "missing": x, "dark": x, "bright": x, "tone": x}' (worst view).
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

SIZE = 256
VIEWS = [(35, 25), (215, 25), (90, 65)]   # yaw, pitch
# Worst view: share of the source's pixels that are gone / much darker / much brighter, and the change of mean colour.
LIMITS = {'missing': 0.02, 'dark': 0.05, 'bright': 0.10, 'tone': 0.04}


def shoot(model, frame, folder, tag):
    """Three renders of one file. `frame` (centre, size) of the source keeps the camera where it was."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=model)
    bpy.context.view_layer.update()
    corners = [o.matrix_world @ Vector(c) for o in scene.objects if o.type == 'MESH' for c in o.bound_box]
    if frame is None:
        low = Vector([min(c[i] for c in corners) for i in range(3)])
        high = Vector([max(c[i] for c in corners) for i in range(3)])
        frame = ((low + high) / 2, (high - low).length or 1)
    centre, span = frame
    camera = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    scene.collection.objects.link(camera)
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = span * 1.04
    camera.data.clip_start, camera.data.clip_end = span * 0.01, span * 10
    scene.camera = camera
    world = bpy.data.worlds.new('w')
    scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes['Background']
    background.inputs['Color'].default_value = (0.75, 0.75, 0.75, 1)
    background.inputs['Strength'].default_value = 0.8
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
    sun.data.energy = 1.6
    scene.collection.objects.link(sun)
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 8
    scene.render.film_transparent = True
    scene.render.threads_mode, scene.render.threads = 'FIXED', 4
    scene.view_settings.view_transform = 'Standard'
    scene.render.resolution_x = scene.render.resolution_y = SIZE
    shots = []
    for i, (yaw, pitch) in enumerate(VIEWS):
        y, p = math.radians(yaw), math.radians(pitch)
        direction = Vector((math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), math.sin(p)))
        camera.location = centre + direction * span * 3
        camera.rotation_euler = sun.rotation_euler = direction.to_track_quat('Z', 'Y').to_euler()
        png = str(Path(folder) / f'{tag}_{i}.png')
        scene.render.filepath = png
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(png)
        shots.append(np.array(image.pixels[:], dtype=np.float32).reshape(SIZE, SIZE, 4))
    return frame, shots


def compare(a, b):
    x, y = a[..., 3] > 0.4, b[..., 3] > 0.4
    both = x & y
    weight = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    la, lb = a[..., :3] @ weight, b[..., :3] @ weight
    mean = lambda shot, seen: float(shot[..., :3][seen].mean()) if seen.any() else 0.0
    return {'missing': float((x & ~y).sum()) / max(int(x.sum()), 1),
            'dark': float((both & (lb < la - 0.176)).sum()) / max(int(both.sum()), 1),
            'bright': float((both & (lb > la + 0.235)).sum()) / max(int(both.sum()), 1),
            'tone': abs(mean(a, x) - mean(b, y))}


source, copy = sys.argv[sys.argv.index('--') + 1:]
with tempfile.TemporaryDirectory() as folder:
    frame, before = shoot(source, None, folder, 'source')
    views = [compare(a, b) for a, b in zip(before, shoot(copy, frame, folder, 'copy')[1])]
worst = {name: round(max(v[name] for v in views), 3) for name in LIMITS}
print('CHECK', json.dumps({'ok': all(worst[name] <= limit for name, limit in LIMITS.items()), **worst}), flush=True)
