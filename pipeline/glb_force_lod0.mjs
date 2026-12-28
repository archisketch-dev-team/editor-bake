// Forced LOD0 of a heavy model whose texture UV is broken into one island per triangle.
//   node pipeline/glb_force_lod0.mjs <in.glb> <out.glb> --target=100000 --max=200000 --errors-mm=0.5,1,2,3 [--expect-mm=W,H,D] [--by-material]
//
// lod_v2.js keeps such a model whole: every triangle is its own UV island, so no edge can be collapsed (prod
// 2026-12-28, a chair of 249,978 triangles: 126,593 places, 748,563 vertices, 2% removed). Here the triangles are
// joined by place only (WELD_MM: exporters leave cracks of 0.001 mm, Draco of 0.03 mm), reduced by shape only with the smallest error
// of --errors-mm that brings the model to --max, and then dressed again:
//   material  the primitive of the closest source triangle that faces the same way. Borders between materials that
//             look different are kept; copies of one material (same values, other name) are reduced as one surface.
//             --by-material: the file came without its textures, so only the same material counts as the same look.
//   UV        a repeating texture laid from the three axis directions at the source's own scale (box mapping). Only
//             for a texture that repeats: UV outside 0..1. An atlas holds each triangle's own picture and is refused.
//   normal    angle weighted, split where the surface turns more than CREASE degrees.
//   parts     a loose part under DROP_MM (screw, washer) may go (user decision 2026-12-28); a larger one never does.
// Exit code 3: not this kind of model, lod_v2.js may reduce it. Exit code 4: loose triangles that cannot be joined or
// dressed again. Nothing may reduce it: a loose triangle shrinks on its own and leaves a hole.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {createRequire} from 'node:module';

const tool = process.env.EB_LOD_TOOL;
if (!tool) throw new Error('EB_LOD_TOOL is not set');
const load = (p) => import(pathToFileURL(path.join(tool, p)).href);
const need = createRequire(path.join(tool, 'package.json'));
const {MeshoptSimplifier: S} = await import(pathToFileURL(need.resolve('meshoptimizer')).href);
// The ESM file, as src/io.js loads it: the CommonJS one has its own Root class and prune() then removes nothing.
const {prune} = await load('node_modules/@gltf-transform/functions/dist/index.js');
const {readDocument, createIO, clearCompression} = await load('src/io.js');
const {validateFormat} = await load('src/validate.js');
const {detectUnits, unitsPerMmByMesh} = await load('src/units.js');

const [input, output, ...rest] = process.argv.slice(2);
const opt = (k, d) => rest.find((a) => a.startsWith(`--${k}=`))?.split('=')[1] ?? d;
const TARGET = Number(opt('target', 100000)), MAX = Number(opt('max', 200000));
const ERRORS = opt('errors-mm', '0.5,1,2,3').split(',').map(Number);
const COPIES_ONLY = rest.includes('--copies-only');
const WELD_MM = 0.05, DROP_MM = Number(opt('drop-mm', 15)), MIN_KEPT = 4;
const CREASE = Math.cos(Number(opt('crease', 40)) * Math.PI / 180);
const expectMm = opt('expect-mm')?.split(',').map(Number).filter((x) => x > 0);
const refuse = (why, code = 3) => { console.error(why); process.exit(code); };

const doc = await readDocument(await fs.readFile(input));
await S.ready;
const perMesh = unitsPerMmByMesh(doc, detectUnits(doc, {expectMm}));
const meshes = doc.getRoot().listMeshes();
const count = () => meshes.reduce((s, m) => s + m.listPrimitives().reduce((t, p) => t + p.getIndices().getCount() / 3, 0), 0);
const before = count(), report = {before, meshes: []};

// Two materials that look the same (everything but the name): the exporter's copies of one material.
const materials = doc.getRoot().listMaterials(), byMaterial = rest.includes('--by-material');
const look = (m) => byMaterial ? String(materials.indexOf(m)) : m ? JSON.stringify([m.getBaseColorFactor(), m.getMetallicFactor(), m.getRoughnessFactor(), m.getEmissiveFactor(),
  m.getAlphaMode(), m.getDoubleSided(), ...['BaseColor', 'MetallicRoughness', 'Normal', 'Occlusion', 'Emissive'].map((k) => {
    const t = m[`get${k}Texture`](); return t ? doc.getRoot().listTextures().indexOf(t) : -1; }),
  m.listExtensions().map((e) => e.extensionName)]) : '';

function gather(mesh, tol) {
  const ids = new Map(), P = [], tri = [], prim = [], uv = [], prims = mesh.listPrimitives();
  prims.forEach((p, pi) => {
    if (p.getMode() !== 4 || p.listTargets().length || p.getAttribute('JOINTS_0')) refuse('not a plain triangle mesh');
    const a = p.getAttribute('POSITION').getArray(), u = p.getAttribute('TEXCOORD_0'), idx = p.getIndices().getArray();
    const own = new Int32Array(a.length / 3);
    for (let i = 0; i < own.length; i++) {
      const q = [a[i*3], a[i*3+1], a[i*3+2]], c = q.map((x) => Math.floor(x / tol)); let g;
      find: for (let x = -1; x < 2; x++) for (let y = -1; y < 2; y++) for (let z = -1; z < 2; z++) {
        for (const j of ids.get(`${c[0]+x},${c[1]+y},${c[2]+z}`) ?? []) if (Math.hypot(P[j*3]-q[0], P[j*3+1]-q[1], P[j*3+2]-q[2]) <= tol) { g = j; break find; }
      }
      if (g === undefined) { g = P.length / 3; P.push(...q); const l = ids.get(c.join()); if (l) l.push(g); else ids.set(c.join(), [g]); }
      own[i] = g;
    }
    const e = [0, 0];
    for (let t = 0; t < idx.length; t += 3) {
      const v = [own[idx[t]], own[idx[t+1]], own[idx[t+2]]];
      if (v[0] === v[1] || v[1] === v[2] || v[0] === v[2]) continue;
      tri.push(...v); prim.push(pi);
      for (let c = 0; c < 3; c++) { if (u) u.getElement(idx[t + c], e); uv.push(e[0], e[1]); }
    }
  });
  return {P: Float32Array.from(P), tri: Uint32Array.from(tri), prim: Int32Array.from(prim), uv: Float64Array.from(uv), prims};
}

const cross = (P, a, b, c) => {
  const ux = P[b*3]-P[a*3], uy = P[b*3+1]-P[a*3+1], uz = P[b*3+2]-P[a*3+2], vx = P[c*3]-P[a*3], vy = P[c*3+1]-P[a*3+1], vz = P[c*3+2]-P[a*3+2];
  return [uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx];
};
// Share of the edges with a triangle on one side only: near 1 = every triangle is loose.
function open({tri}) {
  const n = new Map();
  for (let i = 0; i < tri.length; i++) { const a = tri[i], b = tri[i % 3 === 2 ? i - 2 : i + 1], k = Math.min(a, b) * 2 ** 26 + Math.max(a, b); n.set(k, (n.get(k) ?? 0) + 1); }
  let one = 0; for (const x of n.values()) if (x === 1) one++;
  return n.size ? one / n.size : 0;
}
const uvArea = (uv, t) => Math.abs((uv[t*6+2]-uv[t*6])*(uv[t*6+5]-uv[t*6+1]) - (uv[t*6+4]-uv[t*6])*(uv[t*6+3]-uv[t*6+1]));

// Share of the inner edges where the two triangles have different UV: 1 = one island per triangle.
function broken({tri, uv}) {
  const edge = new Map(); let inner = 0, cut = 0;
  for (let t = 0; t < tri.length / 3; t++) for (let c = 0; c < 3; c++) {
    const d = (c + 1) % 3, a = tri[t*3+c], b = tri[t*3+d], k = a < b ? a * 2 ** 26 + b : b * 2 ** 26 + a;
    const at = (v) => { const s = tri[t*3+c] === v ? c : d; return [uv[t*6+s*2], uv[t*6+s*2+1]]; };
    const lo = at(Math.min(a, b)), hi = at(Math.max(a, b)), o = edge.get(k);
    if (!o) edge.set(k, [...lo, ...hi]);
    else { inner++; if (Math.abs(o[0]-lo[0]) + Math.abs(o[1]-lo[1]) + Math.abs(o[2]-hi[0]) + Math.abs(o[3]-hi[1]) > 1e-3) cut++; }
  }
  return inner ? cut / inner : 0;
}

function reduce(m, target, error, drop) {
  const n = m.P.length / 3, looks = m.prims.map((p) => look(p.getMaterial())), group = looks.map((l) => looks.indexOf(l));
  const owner = new Int32Array(n).fill(-1), lock = new Uint8Array(n);
  m.prim.forEach((pi, t) => { for (let c = 0; c < 3; c++) { const v = m.tri[t*3+c]; if (owner[v] < 0) owner[v] = group[pi]; else if (owner[v] !== group[pi]) lock[v] = 2; } });
  for (let ax = 0; ax < 3; ax++) {
    let lo = 0, hi = 0;
    for (let i = 1; i < n; i++) { if (m.P[i*3+ax] < m.P[lo*3+ax]) lo = i; if (m.P[i*3+ax] > m.P[hi*3+ax]) hi = i; }
    lock[lo] = lock[hi] = 1;
  }
  const [out, err] = S.simplifyWithAttributes(m.tri, m.P, 3, new Float32Array(n), 1, [0], lock, target * 3, error, ['Permissive', 'ErrorAbsolute', 'PreserveFolds']);
  // A part that folded away completely gets its triangles back.
  const par = Int32Array.from({length: n}, (_, i) => i), find = (x) => { while (par[x] !== x) x = par[x] = par[par[x]]; return x; };
  for (let t = 0; t < m.tri.length; t += 3) { par[find(m.tri[t+1])] = find(m.tri[t]); par[find(m.tri[t+2])] = find(m.tri[t]); }
  const alive = new Set(); for (const v of out) alive.add(find(v));
  const box = new Map();
  for (let i = 0; i < n; i++) { const r = find(i); let b = box.get(r); if (!b) box.set(r, b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]);
    for (let k = 0; k < 3; k++) { b[k] = Math.min(b[k], m.P[i*3+k]); b[k+3] = Math.max(b[k+3], m.P[i*3+k]); } }
  for (const [r, b] of box) if (Math.hypot(b[3]-b[0], b[4]-b[1], b[5]-b[2]) < drop) alive.add(r);   // small enough to leave out
  const back = [];
  for (let t = 0; t < m.tri.length; t += 3) if (!alive.has(find(m.tri[t]))) back.push(m.tri[t], m.tri[t+1], m.tri[t+2]);
  const all = new Uint32Array(out.length + back.length); all.set(out); all.set(back, out.length);
  const flat = (t) => Math.hypot(...cross(m.P, all[t], all[t+1], all[t+2])) < 1e-12;
  const kept = []; for (let t = 0; t < all.length; t += 3) if (!flat(t)) kept.push(all[t], all[t+1], all[t+2]);
  return {tri: Uint32Array.from(kept), err, restored: back.length / 3, locked: lock.filter(Boolean).length};
}

// For each new triangle, the closest source triangle that faces the same way.
function nearest(m, tri) {
  const n = m.tri.length / 3, C = new Float32Array(n * 3), N = new Float32Array(n * 3);
  let area = 0;
  for (let t = 0; t < n; t++) {
    const [a, b, c] = [m.tri[t*3], m.tri[t*3+1], m.tri[t*3+2]], x = cross(m.P, a, b, c), l = Math.hypot(...x) || 1; area += l / 2;
    for (let k = 0; k < 3; k++) { C[t*3+k] = (m.P[a*3+k] + m.P[b*3+k] + m.P[c*3+k]) / 3; N[t*3+k] = x[k] / l; }
  }
  const cell = Math.sqrt(area / n) * 2, grid = new Map(), key = (x, y, z) => `${x},${y},${z}`;
  for (let t = 0; t < n; t++) { const k = key(...[0, 1, 2].map((i) => Math.floor(C[t*3+i] / cell))); const g = grid.get(k); if (g) g.push(t); else grid.set(k, [t]); }
  const incident = new Map(); m.tri.forEach((v, i) => { const l = incident.get(v), t = Math.floor(i / 3); if (l) l.push(t); else incident.set(v, [t]); });
  return Int32Array.from({length: tri.length / 3}, (_, t) => {
    const v = [tri[t*3], tri[t*3+1], tri[t*3+2]], x = cross(m.P, ...v), l = Math.hypot(...x) || 1;
    const c = [0, 1, 2].map((k) => (m.P[v[0]*3+k] + m.P[v[1]*3+k] + m.P[v[2]*3+k]) / 3), g = c.map((q) => Math.floor(q / cell));
    let best = -1, score = Infinity;
    const look = (s) => {
      const d = Math.hypot(C[s*3]-c[0], C[s*3+1]-c[1], C[s*3+2]-c[2]), f = (N[s*3]*x[0] + N[s*3+1]*x[1] + N[s*3+2]*x[2]) / l;
      const q = d + (1 - f) * cell; if (q < score) { score = q; best = s; }
    };
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (let d = -1; d <= 1; d++) grid.get(key(g[0]+a, g[1]+b, g[2]+d))?.forEach(look);
    for (const q of v) incident.get(q).forEach(look);
    return best;
  });
}

function dress(m, tri) {
  const from = nearest(m, tri), nt = tri.length / 3, FN = new Float64Array(nt * 3), around = new Map();
  for (let t = 0; t < nt; t++) { const x = cross(m.P, tri[t*3], tri[t*3+1], tri[t*3+2]), l = Math.hypot(...x) || 1; for (let k = 0; k < 3; k++) FN[t*3+k] = x[k] / l;
    for (let c = 0; c < 3; c++) { const v = tri[t*3+c], g = around.get(v); if (g) g.push(t, c); else around.set(v, [t, c]); } }
  const angle = (t, c) => {
    const a = tri[t*3+c], b = tri[t*3+(c+1)%3], d = tri[t*3+(c+2)%3], u = [0,1,2].map((k) => m.P[b*3+k]-m.P[a*3+k]), w = [0,1,2].map((k) => m.P[d*3+k]-m.P[a*3+k]);
    return Math.acos(Math.max(-1, Math.min(1, (u[0]*w[0]+u[1]*w[1]+u[2]*w[2]) / ((Math.hypot(...u) * Math.hypot(...w)) || 1))));
  };
  // UV scale of each primitive: median of sqrt(UV area / area)
  const scale = m.prims.map(() => []);
  for (let t = 0; t < m.prim.length; t++) { const a = Math.hypot(...cross(m.P, m.tri[t*3], m.tri[t*3+1], m.tri[t*3+2])); if (a > 0) scale[m.prim[t]].push(Math.sqrt(uvArea(m.uv, t) / a)); }
  const mid = scale.map((s) => s.sort((a, b) => a - b)[s.length >> 1] ?? 0);
  const made = m.prims.map(() => ({ids: new Map(), P: [], N: [], U: [], I: []}));
  for (let t = 0; t < nt; t++) {
    const pi = m.prim[from[t]], o = made[pi], fn = [FN[t*3], FN[t*3+1], FN[t*3+2]], ab = fn.map(Math.abs);
    const ax = ab[0] >= ab[1] && ab[0] >= ab[2] ? 0 : ab[1] >= ab[2] ? 1 : 2;
    for (let c = 0; c < 3; c++) {
      const v = tri[t*3+c], g = around.get(v), nn = [0, 0, 0];
      for (let i = 0; i < g.length; i += 2) {
        const q = g[i]; if (FN[q*3]*fn[0] + FN[q*3+1]*fn[1] + FN[q*3+2]*fn[2] < CREASE) continue;
        const w = angle(q, g[i+1]); for (let k = 0; k < 3; k++) nn[k] += FN[q*3+k] * w;
      }
      const l = Math.hypot(...nn), nr = l > 1e-6 ? nn.map((x) => x / l) : fn, p = [m.P[v*3], m.P[v*3+1], m.P[v*3+2]];
      const uv = (ax === 0 ? [p[2], -p[1]] : ax === 1 ? [p[0], p[2]] : [p[0], -p[1]]).map((x) => x * mid[pi]);
      const key = `${v}|${nr.map((x) => Math.round(x * 500))}|${uv.map((x) => Math.round(x * 1e5))}`; let i = o.ids.get(key);
      if (i === undefined) { o.ids.set(key, i = o.P.length / 3); o.P.push(...p); o.N.push(...nr); o.U.push(...uv); }
      o.I.push(i);
    }
  }
  return made;
}

for (const mesh of meshes) {
  for (const p of mesh.listPrimitives()) if (!p.getIndices() || !p.getAttribute('NORMAL')) refuse('needs indices and normals');
  const mm1 = perMesh.get(mesh) ?? 1, m = gather(mesh, WELD_MM * mm1), tris = m.tri.length / 3, share = tris / before, cut = broken(m), loose = open(m);
  let lo = Infinity, hi = -Infinity; for (const x of m.uv) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
  const row = {mesh: mesh.getName(), triangles: tris, places: m.P.length / 3, brokenEdges: +cut.toFixed(3), openEdges: +loose.toFixed(3), uv: [lo, hi]};
  report.meshes.push(row);
  if (tris < 5000) continue;                       // a small mesh next to the heavy one stays
  if (loose > 0.5) refuse(`loose triangles that do not touch (${row.openEdges})`, 4);
  if (cut < 0.5) refuse(`UV is not broken (${row.brokenEdges})`);
  // --copies-only (LOD1 / LOD2): only a surface made of copies of a few materials. A model of many different ones (a
  // building, 116 looks) tears into big wrong-coloured triangles when the borders between them move (2026-12-28).
  if (COPIES_ONLY) {
    const values = new Set(m.prims.map((p) => { const x = p.getMaterial(); return x ? JSON.stringify([x.getBaseColorFactor(), x.getMetallicFactor(), x.getRoughnessFactor(), x.getAlphaMode()]) : ''; }));
    row.looks = values.size;
    if (cut < 0.9 || values.size * 4 > m.prims.length) refuse(`not copies of a few materials (${values.size} of ${m.prims.length}, ${row.brokenEdges})`);
  }
  const torn = open(gather(mesh, 1e-6 * mm1)) > 0.5 ? 4 : 3;   // what lod_v2.js would see
  if (hi - lo <= 1.05) refuse('the UV is an atlas', torn);
  if (m.prims.some((p) => p.getMaterial()?.getNormalTexture() || p.listSemantics().some((s) => !['POSITION', 'NORMAL', 'TEXCOORD_0', 'TANGENT'].includes(s)))) refuse('normal map or extra attributes', torn);
  let r;
  for (const mm of ERRORS) { r = reduce(m, Math.floor(TARGET * share), mm * mm1, DROP_MM * mm1); row.errorCapMm = mm; if (r.tri.length / 3 <= MAX * share) break; }
  Object.assign(row, {out: r.tri.length / 3, errorMm: +(r.err / mm1).toFixed(3), restored: r.restored, locked: r.locked});
  const made = dress(m, r.tri), buffer = doc.getRoot().listBuffers()[0];
  m.prims.forEach((p, pi) => {
    let o = made[pi];
    // LOD1 / LOD2: a material left with a few triangles at most (a tiny part) stays as uploaded, Blender's UV2 step
    // welds and drops such leftovers and the level would lose a primitive.
    if (COPIES_ONLY && o.I.length < 3 * MIN_KEPT) return;
    if (!o.I.length) return p.setIndices(doc.createAccessor().setType('SCALAR').setBuffer(buffer).setArray(p.getIndices().getArray().slice(0, 3)));   // keep the material's place
    const set = (sem, type, a) => p.setAttribute(sem, doc.createAccessor().setType(type).setBuffer(buffer).setArray(Float32Array.from(a)));
    set('POSITION', 'VEC3', o.P); set('NORMAL', 'VEC3', o.N); set('TEXCOORD_0', 'VEC2', o.U); p.setAttribute('TANGENT', null);
    p.setIndices(doc.createAccessor().setType('SCALAR').setBuffer(buffer).setArray(o.P.length / 3 > 65535 ? Uint32Array.from(o.I) : Uint16Array.from(o.I)));
  });
}
await doc.transform(prune({propertyTypes: ['Accessor'], keepAttributes: true, keepLeaves: true}));
clearCompression(doc);
const bytes = Buffer.from(await (await createIO()).writeBinary(doc)), format = await validateFormat(bytes);
if (!format.valid) throw new Error(JSON.stringify(format.messages.filter((x) => x.severity === 0).slice(0, 5)));
await fs.writeFile(output, bytes);
report.after = count(); report.share = +(report.after / before).toFixed(4); report.limit = report.after > MAX ? 'error' : null; report.bytes = bytes.length;
report.vertices = meshes.reduce((s, m) => s + m.listPrimitives().reduce((t, p) => t + p.getAttribute('POSITION').getCount(), 0), 0);
await fs.writeFile(output.replace(/\.glb$/i, '') + '.json', JSON.stringify(report, null, 1));
console.log(JSON.stringify(report));
