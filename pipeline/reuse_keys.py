"""Change keys of the furniture bake input, for the partial rebake (pipeline/reuse_plan.py).

Run: blender -b <furniture_prebake_nf.blend> --python reuse_keys.py -- <out keys.json>

Everything the furniture lightmap of a placement depends on, as keys a later bake can compare:
  pieces  one key per placement (lm_piece) over its own bake input: world positions, corner normals, every UV
          layer except the atlas (SimpleBake moves with the packing), colour attributes, smooth flags and the
          bake material of each face (node graph from the material output, images by path). Plus its box.
  lights  one key per light that renders (type, settings, nodes, transform) with its position; suns go to global
  env     the other render meshes (space, windows, doors) as 1 m cells: a cell key is the sum of its faces' keys,
          so a moved wall changes only the cells it left and entered
  global  world, the BAKE_WHITE group, sun lights, collection instances, the scene's light path settings
Scene units are 10 cm (furn_lm.py). Positions are rounded to 0.1 mm, normals to 1e-3, UVs to 1e-6, so the
same scene gives the same keys; a model or placement change gives a new piece key."""
import hashlib
import json
import sys
import time

import bpy
import numpy as np

T0 = time.perf_counter()
out = sys.argv[sys.argv.index('--') + 1]
CELL = 10.0                     # env cell size in scene units (1 m)
CHUNK = 6_000_000               # loops hashed per batch (bounded memory on 20 M-face scenes)
SKIP = {'rna_type', 'name', 'label', 'location', 'location_absolute', 'width', 'height', 'dimensions', 'select',
        'show_options', 'show_preview', 'hide', 'show_texture', 'use_custom_color', 'color', 'parent',
        'bl_idname', 'bl_label', 'bl_description', 'bl_icon', 'bl_static_type', 'bl_width_default', 'bl_width_min',
        'bl_width_max', 'bl_height_default', 'bl_height_min', 'bl_height_max', 'type', 'warning_propagation',
        'color_tag', 'is_active_output', 'users', 'use_fake_user', 'is_evaluated', 'original', 'session_uid',
        'is_editmode', 'is_library_indirect', 'library', 'library_weak_reference', 'asset_data', 'is_missing',
        'is_runtime_data', 'tag', 'use_extra_user', 'name_full', 'id_type', 'is_embedded_data', 'preview',
        'override_library', 'animation_data', 'cycles', 'id_properties_ensure', 'description'}


def val(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (str, int, bool)) or v is None:
        return v
    if isinstance(v, set):
        return tuple(sorted(v))
    try:
        return tuple(val(x) for x in v)
    except TypeError:
        return repr(type(v).__name__)


def rna_props(data):
    parts = []
    for p in data.bl_rna.properties:
        if p.identifier in SKIP or p.type in ('POINTER', 'COLLECTION'):
            continue
        try:
            parts.append((p.identifier, val(getattr(data, p.identifier))))
        except Exception:                      # write-only / context-dependent props
            continue
    return parts


TREES = {}


def tree_sig(tree):
    """Node graph reached from the tree's outputs (disconnected leftovers do not count)."""
    if tree is None:
        return None
    key = tree.as_pointer()
    if key in TREES:
        return TREES[key]
    TREES[key] = ('cycle', tree.name)
    memo = {}

    def node(n):
        k = n.as_pointer()
        if k in memo:
            return ('ref', n.name)
        memo[k] = None
        parts = [n.bl_idname, rna_props(n)]
        img = getattr(n, 'image', None)
        if img is not None:
            parts.append(('image', img.name, img.filepath, img.source, img.colorspace_settings.name, img.alpha_mode))
        if getattr(n, 'node_tree', None) is not None:
            parts.append(('group', tree_sig(n.node_tree)))
        for s in n.inputs:
            if s.is_linked:
                for link in s.links:
                    if link.is_valid and not link.is_muted:
                        parts.append((s.identifier, link.from_socket.identifier, node(link.from_node)))
            elif hasattr(s, 'default_value'):
                parts.append((s.identifier, val(s.default_value)))
        memo[k] = parts
        return parts

    outs = [n for n in tree.nodes if n.bl_idname in ('ShaderNodeOutputMaterial', 'ShaderNodeOutputWorld',
                                                     'ShaderNodeOutputLight', 'NodeGroupOutput')
            and getattr(n, 'is_active_output', True)]
    sig = repr([node(n) for n in sorted(outs, key=lambda n: n.name)])
    TREES[key] = sig
    return sig


def h64(text):
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), 'little')


def mat_sig(m):
    if m is None:
        return 'none'
    return repr((tree_sig(m.node_tree) if m.use_nodes else None, val(m.diffuse_color)))


def mix(x):
    with np.errstate(over='ignore'):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def lane(cols, seed):
    """64-bit key per row of int64 columns (order of the columns matters)."""
    h = np.full(len(cols[0]), np.uint64(seed), np.uint64)
    for c in cols:
        h = mix(h ^ np.ascontiguousarray(c, np.int64).view(np.uint64))
    return h


def world(co, m):
    return co @ m[:3, :3].T + m[:3, 3]


def q(a, scale):
    return np.round(np.asarray(a, np.float64) * scale).astype(np.int64)


# ---------------------------------------------------------------- pieces
scene = bpy.context.scene
obj = bpy.data.objects['Furniture_High']
me = obj.data
nf, nl, nv = len(me.polygons), len(me.loops), len(me.vertices)
mw = np.array(obj.matrix_world, np.float64)
pid = np.empty(nf, np.int32); me.attributes['lm_piece'].data.foreach_get('value', pid)
ls = np.empty(nf, np.int32); me.polygons.foreach_get('loop_start', ls)
lt = np.empty(nf, np.int32); me.polygons.foreach_get('loop_total', lt)
mi = np.empty(nf, np.int32); me.polygons.foreach_get('material_index', mi)
sm = np.empty(nf, bool); me.polygons.foreach_get('use_smooth', sm)
lv = np.empty(nl, np.int32); me.loops.foreach_get('vertex_index', lv)
co = np.empty(nv * 3, np.float32); me.vertices.foreach_get('co', co)
coq = q(world(co.reshape(-1, 3).astype(np.float64), mw), 1000)          # 1e-3 units = 0.1 mm
del co
cn = np.empty(nl * 3, np.float32); me.corner_normals.foreach_get('vector', cn)
cnq = q(cn.reshape(-1, 3), 1000).astype(np.int32)
del cn
mat_h = np.array([h64(mat_sig(m)) for m in me.materials] or [0], np.uint64)
face_h = lane([mat_h[np.clip(mi, 0, len(mat_h) - 1)].view(np.int64), lt, sm.astype(np.int64)], 1)
uvs = []
for layer in me.uv_layers:
    if layer.name == 'SimpleBake':
        continue
    buf = np.empty(nl * 2, np.float32); layer.data.foreach_get('uv', buf)
    uvs.append((layer.name, q(buf.reshape(-1, 2), 1e6).astype(np.int64)))
    del buf
cols = []                                       # colour attributes a material may read (vertex / corner colours)
for a in me.color_attributes:
    n = nv if a.domain == 'POINT' else nl
    buf = np.empty(n * 4, np.float32); a.data.foreach_get('color', buf)
    cols.append((a.name, a.domain, q(buf.reshape(-1, 4), 1e4).astype(np.int32)))
    del buf
order = np.argsort(pid, kind='stable')
fcount = np.bincount(pid)
fstart = np.r_[0, np.cumsum(fcount)]
pieces = {}
ids = np.flatnonzero(fcount)
ploops = np.bincount(pid, weights=lt, minlength=len(fcount)).astype(np.int64)
p0 = 0
while p0 < len(ids):
    # a batch of whole pieces, about CHUNK loops
    p1, loops = p0 + 1, int(ploops[ids[p0]])
    while p1 < len(ids) and loops + ploops[ids[p1]] <= CHUNK:
        loops += int(ploops[ids[p1]]); p1 += 1
    batch = ids[p0:p1]
    faces = np.concatenate([order[fstart[p]:fstart[p + 1]] for p in batch])
    tots = lt[faces]
    offs = np.cumsum(tots) - tots
    lidx = np.arange(int(tots.sum())) - np.repeat(offs, tots) + np.repeat(ls[faces], tots)
    vi = lv[lidx]
    pc = coq[vi]
    loop_cols = [pc[:, 0], pc[:, 1], pc[:, 2], cnq[lidx, 0], cnq[lidx, 1], cnq[lidx, 2]]
    for _name, u in uvs:
        loop_cols += [u[lidx, 0], u[lidx, 1]]
    for _name, dom, c in cols:
        src = c[vi] if dom == 'POINT' else c[lidx]
        loop_cols += [src[:, 0], src[:, 1], src[:, 2], src[:, 3]]
    loop_h = lane(loop_cols, 2)
    fh = face_h[faces]
    fpos = 0
    lpos = 0
    for p in batch:
        nfp = int(fcount[p])
        nlp = int(tots[fpos:fpos + nfp].sum())
        d = hashlib.blake2b(digest_size=16)
        d.update(fh[fpos:fpos + nfp].tobytes()); d.update(loop_h[lpos:lpos + nlp].tobytes())
        seg = pc[lpos:lpos + nlp]
        pieces[str(int(p))] = {'own': d.hexdigest(), 'faces': nfp,
                               'lo': (seg.min(0) / 1000).round(3).tolist(), 'hi': (seg.max(0) / 1000).round(3).tolist()}
        fpos += nfp; lpos += nlp
    del lidx, vi, pc, loop_cols, loop_h, fh
    p0 = p1
del coq, cnq, uvs, cols, order

# ---------------------------------------------------------------- lights, env cells, global
glob = [('world', tree_sig(scene.world.node_tree) if scene.world and scene.world.use_nodes else None),
        ('world_color', val(scene.world.color) if scene.world else None),
        ('furniture_matrix', val([round(x, 6) for row in obj.matrix_world for x in row])),
        ('white', tree_sig(bpy.data.node_groups['BAKE_WHITE']) if 'BAKE_WHITE' in bpy.data.node_groups else None),
        ('cycles', [(k, val(getattr(scene.cycles, k, None))) for k in (
            'max_bounces', 'diffuse_bounces', 'glossy_bounces', 'transmission_bounces', 'volume_bounces',
            'transparent_max_bounces', 'caustics_reflective', 'caustics_refractive', 'sample_clamp_direct',
            'sample_clamp_indirect', 'blur_glossy', 'use_light_tree', 'light_sampling_threshold')])]
lights = []
dg = bpy.context.evaluated_depsgraph_get()
env_h1, env_h2, env_cell = [], [], []
VIS = ('visible_camera', 'visible_diffuse', 'visible_glossy', 'visible_transmission', 'visible_volume_scatter',
       'visible_shadow', 'is_holdout', 'is_shadow_catcher')
for o in sorted(scene.objects, key=lambda o: o.name):
    if o.hide_render or o == obj:
        continue
    if o.type == 'LIGHT':
        d = o.data
        sig = repr((rna_props(d), tree_sig(d.node_tree) if getattr(d, 'use_nodes', False) else None,
                    [(k, val(getattr(o, k, None))) for k in VIS],
                    val([round(x, 4) for row in o.matrix_world for x in row])))
        if d.type == 'SUN':
            glob.append(('sun', sig))
        else:
            lights.append({'key': hashlib.blake2b(sig.encode(), digest_size=16).hexdigest(),
                           'pos': [round(x, 3) for x in o.matrix_world.translation]})
        continue
    if o.instance_type == 'COLLECTION' and o.instance_collection:
        glob.append(('instance', o.instance_collection.name, val([round(x, 4) for row in o.matrix_world for x in row])))
        continue
    if o.type != 'MESH':
        continue
    em = o.evaluated_get(dg).to_mesh()
    try:
        if not len(em.polygons):
            continue
        m = np.array(o.matrix_world, np.float64)
        n_f, n_l = len(em.polygons), len(em.loops)
        e_ls = np.empty(n_f, np.int32); em.polygons.foreach_get('loop_start', e_ls)
        e_lt = np.empty(n_f, np.int32); em.polygons.foreach_get('loop_total', e_lt)
        e_mi = np.empty(n_f, np.int32); em.polygons.foreach_get('material_index', e_mi)
        e_lv = np.empty(n_l, np.int32); em.loops.foreach_get('vertex_index', e_lv)
        e_co = np.empty(len(em.vertices) * 3, np.float32); em.vertices.foreach_get('co', e_co)
        wc = world(e_co.reshape(-1, 3).astype(np.float64), m)[e_lv]
        e_cn = np.empty(n_l * 3, np.float32); em.corner_normals.foreach_get('vector', e_cn)
        e_cn = e_cn.reshape(-1, 3) @ np.linalg.inv(m[:3, :3]).T          # normal matrix (any scale)
        e_cn /= np.maximum(np.linalg.norm(e_cn, axis=1, keepdims=True), 1e-12)
        wq = q(wc, 1000)
        e_mat = np.array([h64(mat_sig(s.material)) for s in o.material_slots] or [0], np.uint64)
        fm = e_mat[np.clip(e_mi, 0, len(e_mat) - 1)].view(np.int64)
        cols_ = [wq[:, 0], wq[:, 1], wq[:, 2], *q(e_cn, 1000).T]
        for seed, acc in ((3, env_h1), (4, env_h2)):
            with np.errstate(over='ignore'):
                lh = lane(cols_, seed)
                f = np.add.reduceat(lh, e_ls) if n_l else lh             # loop order inside a face does not matter
                acc.append(mix(f ^ mix(fm.view(np.uint64) ^ np.uint64(seed)) ^ e_lt.astype(np.uint64)))
        cen = np.add.reduceat(wc, e_ls, axis=0) / e_lt[:, None]
        env_cell.append(np.floor(cen / CELL).astype(np.int64))
    finally:
        o.evaluated_get(dg).to_mesh_clear()
env = {}
if env_cell:
    cell = np.concatenate(env_cell)
    h1, h2 = np.concatenate(env_h1), np.concatenate(env_h2)
    uniq, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.ravel()
    s1 = np.zeros(len(uniq), np.uint64); s2 = np.zeros(len(uniq), np.uint64)
    with np.errstate(over='ignore'):
        np.add.at(s1, inv, h1); np.add.at(s2, inv, h2)
    env = {f'{c[0]},{c[1]},{c[2]}': f'{int(a):016x}{int(b):016x}' for c, a, b in zip(uniq.tolist(), s1, s2)}
out_keys = {'version': 1, 'cell': CELL, 'pieces': pieces, 'lights': sorted(lights, key=lambda x: x['key']), 'env': env,
            'global': hashlib.blake2b(repr(glob).encode(), digest_size=16).hexdigest()}
with open(out, 'w') as fp:
    json.dump(out_keys, fp, sort_keys=True)
print('REUSE_KEYS', json.dumps({'pieces': len(pieces), 'faces': nf, 'lights': len(lights), 'env_cells': len(env),
                                'sec': round(time.perf_counter() - T0, 1)}), flush=True)
