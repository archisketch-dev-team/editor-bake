"""Draw the Space_Lightmap 'SimpleBake' UV (8 UDIM tiles) into one PNG."""
import sys
import bpy
import numpy as np

blend, out = sys.argv[sys.argv.index('--') + 1:]
with bpy.data.libraries.load(blend, link=False) as (f, t):
    t.objects = ['Space_Lightmap']
me = t.objects[0].data
uvl = me.uv_layers['SimpleBake'].data
W, H = 4096, 512
img = np.full((H, W, 3), 30, np.uint8)
for x in range(0, W, 512):
    img[:, x:x + 2] = 120
def line(a, b):
    n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
    xs = np.linspace(a[0], b[0], n).astype(int).clip(0, W - 1)
    ys = np.linspace(a[1], b[1], n).astype(int).clip(0, H - 1)
    img[ys, xs] = (255, 210, 60)
for p in me.polygons:
    pts = [(uvl[i].uv.x * 512, (1 - uvl[i].uv.y) * 512) for i in p.loop_indices]
    for i in range(len(pts)):
        line(pts[i - 1], pts[i])
pix = bpy.data.images.new('layout', W, H)
rgba = np.ones((H, W, 4), np.float32)
rgba[..., :3] = img[::-1] / 255
pix.pixels.foreach_set(rgba.ravel())
pix.filepath_raw = out
pix.file_format = 'PNG'
pix.save()
print('LAYOUT saved', out)
