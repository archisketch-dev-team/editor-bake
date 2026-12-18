"""orient_probe._spatial_groups: whole pieces in about ceil(faces / cap) groups of at most cap faces, every face in
exactly one group, shadow casters only from other pieces and at most occ_cap faces.

166 pieces of 100 faces with a 1000-face cap (16.6 caps, like BDCG production's 32 halved groups):
17 groups, where halving until a part fits made 32.

Run: blender -b --factory-startup --python-exit-code 1 --python tests/blender_orient_groups.py
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import orient_probe  # noqa: E402

PIECES, SIDE, CAP, OCC_CAP = 166, 10, 1000, 1500     # a piece is a SIDE x SIDE grid of quads


def pieces_mesh():
    verts, faces, label = [], [], []
    cols = 14
    for p in range(PIECES):
        x0, y0 = (p % cols) * 15.0, (p // cols) * 15.0
        base = len(verts)
        verts += [(x0 + i, y0 + j, 0.0) for j in range(SIDE + 1) for i in range(SIDE + 1)]
        for j in range(SIDE):
            for i in range(SIDE):
                a = base + j * (SIDE + 1) + i
                faces.append((a, a + 1, a + SIDE + 2, a + SIDE + 1))
                label.append(p)
    me = bpy.data.meshes.new('pieces')
    me.from_pydata(verts, [], faces)
    me.update()
    me.attributes.new('lm_piece', 'INT', 'FACE').data.foreach_set('value', np.array(label, np.int32))
    obj = bpy.data.objects.new('pieces', me)
    bpy.context.scene.collection.objects.link(obj)
    return obj, np.array(label)


obj, label = pieces_mesh()
nf = len(obj.data.polygons)
groups = orient_probe._spatial_groups(obj.data, obj, CAP, 20.0, OCC_CAP)

sizes = [len(g) for g, _ in groups]
assert len(groups) == math.ceil(nf / CAP), (len(groups), sizes)
assert max(sizes) <= CAP, sizes
every = np.sort(np.concatenate([g for g, _ in groups]))
assert np.array_equal(every, np.arange(nf)), 'a face is missing or in two groups'
for g, occ in groups:
    own = set(np.unique(label[g]).tolist())
    assert all(np.count_nonzero(label == p) == np.count_nonzero(label[g] == p) for p in own), 'a piece was split'
    assert len(occ) <= OCC_CAP, len(occ)
    assert not own & set(np.unique(label[occ]).tolist()), 'a group casts its own shadow twice'
    assert len(occ), 'neighbours within reach should cast shadows'
print('ORIENT_GROUPS_OK', len(groups), 'groups, sizes', min(sizes), '-', max(sizes))
