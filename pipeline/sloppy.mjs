// Topology-free simplification (meshoptimizer simplifySloppy) for the far level of instanced products (furn_lod.py lod3).
// The regular tool keeps open borders and attribute seams, so chairs made of many open parts kept 64-82 % even at 3 cm.
// Sloppy merges vertices on a grid instead; the kept vertices keep all their attributes (lightmap UV, normal, colour).
// Run: node sloppy.mjs <in.bin> <out.bin>   (EB_LOD_TOOL = glb-lod-optimizer checkout with meshoptimizer)
// in:  u32 meshes, then per mesh u32 vertices, u32 indices, f32 target_ratio, f32 error_m, f32 positions[], u32 indices[]
// out: per mesh u32 indices, u32 indices[]
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const tool = process.env.EB_LOD_TOOL || path.join(process.env.HOME, '.local/webopt/glb-lod-optimizer');
// meshoptimizer <= 0.2x ships index.module.js, 1.x only index.js (glb-lod-optimizer #8 moved to 1.3.0).
const mo = path.join(tool, 'node_modules/meshoptimizer');
const entry = ['index.module.js', 'index.js'].map((f) => path.join(mo, f)).find((f) => fs.existsSync(f));
if (!entry) throw new Error(`meshoptimizer not found under ${mo}`);
const { MeshoptSimplifier } = await import(pathToFileURL(entry).href);
await MeshoptSimplifier.ready;

const buf = fs.readFileSync(process.argv[2]);
const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
let o = 0;
const n = dv.getUint32(o, true); o += 4;
const out = [];
for (let m = 0; m < n; m++) {
  const vc = dv.getUint32(o, true), ic = dv.getUint32(o + 4, true);
  const ratio = dv.getFloat32(o + 8, true), errM = dv.getFloat32(o + 12, true);
  o += 16;
  const pos = new Float32Array(buf.buffer.slice(buf.byteOffset + o, buf.byteOffset + o + vc * 12)); o += vc * 12;
  const idx = new Uint32Array(buf.buffer.slice(buf.byteOffset + o, buf.byteOffset + o + ic * 4)); o += ic * 4;
  let res = idx;
  if (ic >= 36) {
    const scale = MeshoptSimplifier.getScale(pos, 3) || 1;
    const target = Math.max(12, Math.floor(ic * ratio / 3) * 3);
    const [r] = MeshoptSimplifier.simplifySloppy(idx, pos, 3, null, target, errM / scale);
    if (r.length >= 3) res = r;
  }
  const head = Buffer.alloc(4); head.writeUInt32LE(res.length, 0);
  out.push(head, Buffer.from(res.buffer, res.byteOffset, res.byteLength));
}
fs.writeFileSync(process.argv[3], Buffer.concat(out));
