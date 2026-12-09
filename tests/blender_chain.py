"""pipeline/blender_chain.py: scripts chained in one Blender give the same blend as one Blender per script, the
hand-over blends are not written (a stale copy is removed), VAR=value reaches only its own script, save_mainfile()
after a skipped load writes the blend in memory (not the earlier file), and a failing script fails the chain.

Run: blender -b --factory-startup --python-exit-code 1 --python tests/blender_chain.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy

PIPE = Path(__file__).resolve().parents[1] / 'pipeline'
BL = bpy.app.binary_path
tmp = Path(tempfile.mkdtemp(prefix='blender_chain_'))

# input: the bake scene 'Scene' with Space_Lightmap (one zero-area face for space_drop_flat) and two materials
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.window.scene.name = 'Scene'
me = bpy.data.meshes.new('Space_Lightmap')
me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (3, 0, 0)], [], [(0, 1, 2, 3), (1, 4, 5)])
for name in ('wall', 'glass'):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    me.materials.append(m)
me.polygons[1].material_index = 1
o = bpy.data.objects.new('Space_Lightmap', me)
bpy.context.scene.collection.objects.link(o)
src = tmp / 'in.blend'
bpy.ops.wm.save_as_mainfile(filepath=str(src))

# probe script: records an env var it sees, then saves its input to its output (both in this script's own args)
probe = tmp / 'probe.py'
probe.write_text('import os, sys, bpy\n'
                 'a, b, rec = sys.argv[sys.argv.index("--") + 1:]\n'
                 'bpy.ops.wm.open_mainfile(filepath=a)\n'
                 'open(rec, "a").write(os.environ.get("CHAIN_TEST", "-") + "\\n")\n'
                 'bpy.ops.wm.save_as_mainfile(filepath=b)\n')


def run(*args):
    r = subprocess.run([BL, '-b', '--factory-startup', '--python-exit-code', '1', *args], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def summary(path):
    code = ('import bpy, json, sys; m = bpy.data.objects["Space_Lightmap"].data; '
            'print("SUM", json.dumps({"faces": len(m.polygons), "mat": [p.material_index for p in m.polygons], '
            '"groups": sorted(n.node_tree.name for x in bpy.data.materials if x.node_tree for n in x.node_tree.nodes '
            'if n.type == "GROUP"), "linked": sorted(l.to_node.name for x in bpy.data.materials if x.node_tree '
            'for l in x.node_tree.links if l.to_socket.name == "Surface")}))')
    rc, out = run(str(path), '--python-expr', code)
    assert rc == 0, out
    return json.loads(next(l for l in out.splitlines() if l.startswith('SUM '))[4:])


# one Blender per script (the old path)
sep_a, sep_b, sep_rec = tmp / 'sep_white.blend', tmp / 'sep_out.blend', tmp / 'sep.rec'
for args in (['--python', str(PIPE / 'white_materials.py'), '--', str(src), str(sep_a)],
             ['--python', str(PIPE / 'space_drop_flat.py'), '--', str(sep_a)],
             ['--python', str(probe), '--', str(sep_a), str(sep_b), str(sep_rec)]):
    rc, out = run(*args)
    assert rc == 0, out

# the same scripts chained; a stale hand-over blend from an earlier run must go
ch_a, ch_b, ch_rec = tmp / 'ch_white.blend', tmp / 'ch_out.blend', tmp / 'ch.rec'
ch_a.write_bytes(b'stale')
rc, out = run('--python', str(PIPE / 'blender_chain.py'), '--',
              str(PIPE / 'white_materials.py'), str(src), str(ch_a), '::',
              'CHAIN_TEST=drop', str(PIPE / 'space_drop_flat.py'), str(ch_a), '::',
              str(probe), str(ch_a), str(ch_b), str(ch_rec))
assert rc == 0, out
assert 'BLENDER_CHAIN done 3 scripts' in out and 'saves skipped 2, loads skipped 2' in out, out
assert not ch_a.exists(), 'hand-over blend written or stale copy left'
assert ch_rec.read_text() == '-\n', ch_rec.read_text()            # CHAIN_TEST was set for space_drop_flat only
assert sep_rec.read_text() == '-\n'
s_sep, s_ch = summary(sep_b), summary(ch_b)
assert s_sep == s_ch, (s_sep, s_ch)
assert s_ch['faces'] == 1 and s_ch['groups'] == ['BAKE_WHITE', 'BAKE_WHITE'], s_ch
assert summary(src)['faces'] == 2, 'the input blend was overwritten'

# a failing script fails the chain (exit code 1), and its output is not written
bad = tmp / 'bad.py'
bad.write_text('raise SystemExit("broken on purpose")\n')
rc, out = run('--python', str(PIPE / 'blender_chain.py'), '--',
              str(PIPE / 'white_materials.py'), str(src), str(tmp / 'f1.blend'), '::', str(bad), str(tmp / 'f1.blend'))
assert rc == 1 and 'broken on purpose' in out, (rc, out[-2000:])
print('BLENDER_CHAIN_TEST ok', tmp, flush=True)
