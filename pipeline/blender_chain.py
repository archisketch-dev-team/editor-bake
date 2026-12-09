"""Run several pipeline Blender scripts one after another in ONE Blender process.

Each script stays as it is (it opens its input blend and saves its output blend). The chain only skips the
hand-over: when a script saves a blend that the NEXT script names as an argument, nothing is written, and when
that next script opens it, nothing is loaded -- the scene already in memory is the one it would have read.
Every other open / save is real, so the last script's output and any blend no later script reads are written.
Run: blender -b --python-exit-code 1 --python blender_chain.py -- \
       [VAR=value ...] script1.py args... :: [VAR=value ...] script2.py args... :: ...
VAR=value before a script are set for that script only (as `env VAR=value blender ...` did). A failing script
stops the chain with exit code 1, like its own Blender run would.
run_pipeline.sh: EB_BLENDER_CHAIN=0 runs one Blender per script again (the in-between blends are then written).
"""
import os
import runpy
import sys
import time
import types

import bpy


def parse(argv):
    steps, cur = [], []
    for a in argv + ['::']:
        if a != '::':
            cur.append(a)
            continue
        env, i = {}, 0
        while i < len(cur) and '=' in cur[i] and not cur[i].endswith('.py'):
            k, v = cur[i].split('=', 1)
            env[k] = v
            i += 1
        if i >= len(cur):
            raise SystemExit(f'BLENDER_CHAIN: no script in {cur}')
        steps.append({'env': env, 'script': cur[i], 'args': cur[i + 1:]})
        cur = []
    return steps


def norm(p):
    return os.path.realpath(os.path.abspath(bpy.path.abspath(p))) if p else ''


steps = parse(sys.argv[sys.argv.index('--') + 1:])
real_wm = bpy.ops.wm                     # bpy.ops.<module> is made on each access; ours is set on bpy.ops below
# pending: a blend kept in memory that the next script has not opened yet.
# current: the blend the scene in memory stands for when it differs from bpy.data.filepath (save_mainfile goes there).
state = {'pending': '', 'current': '', 'next_args': set(), 'skipped_save': 0, 'skipped_open': 0}


def open_mainfile(*a, **kw):
    p = norm(kw.get('filepath', ''))
    if p and p == state['pending']:
        state['pending'] = ''
        state['skipped_open'] += 1
        print('BLENDER_CHAIN open skipped (in memory):', p, flush=True)
        return {'FINISHED'}
    if state['pending']:
        raise RuntimeError(f'BLENDER_CHAIN: {state["pending"]} was kept in memory, but the next script opened {p}')
    state['current'] = ''
    return real_wm.open_mainfile(*a, **kw)


def save_as_mainfile(*a, **kw):
    p = norm(kw.get('filepath', ''))
    if p and p in state['next_args']:
        # the next script reads this blend: keep it in memory. An older copy on disk would be stale.
        if os.path.exists(p):
            os.remove(p)
        state['pending'] = state['current'] = p
        state['skipped_save'] += 1
        print('BLENDER_CHAIN save skipped (next script reads it from memory):', p, flush=True)
        return {'FINISHED'}
    r = real_wm.save_as_mainfile(*a, **kw)
    if not kw.get('copy', False):
        state['current'] = ''            # bpy.data.filepath is this blend now
    return r


def save_mainfile(*a, **kw):
    if state['current'] and not kw.get('filepath'):
        # bpy.data.filepath is still an earlier blend (the hand-over was not written): save to the one in memory
        return save_as_mainfile(filepath=state['current'])
    return real_wm.save_mainfile(*a, **kw)


wm = types.ModuleType('bpy.ops.wm')
wm.__getattr__ = lambda name: getattr(real_wm, name)
wm.open_mainfile, wm.save_as_mainfile, wm.save_mainfile = open_mainfile, save_as_mainfile, save_mainfile
bpy.ops.wm = wm

t_all = time.perf_counter()
argv0 = sys.argv[:sys.argv.index('--')]
for n, st in enumerate(steps):
    nxt = steps[n + 1] if n + 1 < len(steps) else None
    state['next_args'] = {norm(a) for a in nxt['args']} if nxt else set()
    saved_env = {k: os.environ.get(k) for k in st['env']}
    os.environ.update(st['env'])
    sys.argv = argv0 + ['--'] + st['args']
    name = os.path.basename(st['script'])
    print(f'BLENDER_CHAIN start {n + 1}/{len(steps)} {name}', flush=True)
    t0 = time.perf_counter()
    try:
        runpy.run_path(st['script'], run_name='__main__')
    except SystemExit as e:
        if e.code not in (0, None):
            raise RuntimeError(f'BLENDER_CHAIN {name} exited: {e.code}') from None
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    print(f'BLENDER_CHAIN_STEP {name} {time.perf_counter() - t0:.1f}', flush=True)
if state['pending']:
    raise RuntimeError(f'BLENDER_CHAIN: {state["pending"]} was kept for a script that did not open it')
print(f'BLENDER_CHAIN done {len(steps)} scripts {time.perf_counter() - t_all:.1f}s, '
      f'saves skipped {state["skipped_save"]}, loads skipped {state["skipped_open"]}', flush=True)
