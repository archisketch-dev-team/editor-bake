"""Faces per material name, old unwrap vs model-cache unwrap."""
import collections, json, sys
import bpy
import numpy as np

res = []
for p in sys.argv[sys.argv.index('--') + 1:]:
    bpy.ops.wm.open_mainfile(filepath=p)
    me = bpy.data.objects['Furniture_High'].data
    mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi)
    names = [m.name if m else None for m in me.materials]
    c = collections.Counter()
    for i, n in zip(*np.unique(mi, return_counts=True)):
        c[names[i] if i < len(names) else f'#{i}'] += int(n)
    res.append(c)
a, b = res
diff = sorted(((k, a.get(k, 0), b.get(k, 0)) for k in set(a) | set(b) if abs(a.get(k, 0) - b.get(k, 0)) > 50),
              key=lambda r: -abs(r[1] - r[2]))
print('MC', json.dumps({'materials_old': len(a), 'materials_new': len(b), 'differ': len(diff), 'top': diff[:25]}), flush=True)
