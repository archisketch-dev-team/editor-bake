// Inspect or decompress a GLB for the product UV2 step.
//   node glb_uv2.mjs check in.glb            -> JSON {primitives, missing, outOfRange, islands, fragmented}
//     fragmented: UV2 섬이 너무 잘게 쪼개진 primitive 수(섬당 삼각형 < FRAG_TRIS). 이런 UV2 는 LOD 를 막는다
//     (갈라진 점 대부분이 섬 경계라 줄일 수 없다, 2026-12-11 멀티책상세트: 섬 16.5만 개, 중간값 삼각형 1개).
//   node glb_uv2.mjs plain in.glb out.glb    -> same GLB without Draco/Meshopt (Blender cannot import them)
// Needs EB_LOD_TOOL (glb-lod-optimizer checkout, for its glTF IO setup).
import {pathToFileURL} from 'node:url';
import path from 'node:path';

const tool = path.resolve(process.env.EB_LOD_TOOL);
const {createIO, clearCompression} = await import(pathToFileURL(path.join(tool, 'src/io.js')));
const [mode, input, output] = process.argv.slice(2);
const io = await createIO();
const doc = await io.read(input);

if (mode === 'check') {
  const FRAG_TRIS = Number(process.env.EB_UV2_FRAG_TRIS || 8);
  let primitives = 0, missing = 0, outOfRange = 0, islands = 0, fragmented = 0, triangles = 0;
  for (const mesh of doc.getRoot().listMeshes())
    for (const prim of mesh.listPrimitives()) {
      if (prim.getMode() !== 4) continue;
      primitives++;
      const uv = prim.getAttribute('TEXCOORD_1');
      if (!uv) { missing++; continue; }
      const a = uv.getArray();
      for (let i = 0; i < a.length; i++) if (!(a[i] >= -1e-4 && a[i] <= 1 + 1e-4)) { outOfRange++; break; }
      // 섬: 위치와 UV2 가 같은 점을 같은 점으로 보고 이어진 삼각형 묶음
      const p = prim.getAttribute('POSITION').getArray(), ix = prim.getIndices()?.getArray();
      if (!ix) continue;
      const id = new Map(), vid = new Int32Array(p.length / 3);
      for (let i = 0; i < vid.length; i++) {
        const k = `${p[i*3]},${p[i*3+1]},${p[i*3+2]},${a[i*2]},${a[i*2+1]}`;
        let v = id.get(k); if (v === undefined) id.set(k, v = id.size); vid[i] = v;
      }
      const par = Int32Array.from({length: id.size}, (_, i) => i);
      const find = (x) => { while (par[x] !== x) x = par[x] = par[par[x]]; return x; };
      for (let t = 0; t < ix.length; t += 3) {
        const r = find(vid[ix[t]]); par[find(vid[ix[t+1]])] = r; par[find(vid[ix[t+2]])] = r;
      }
      const roots = new Set(); for (let t = 0; t < ix.length; t += 3) roots.add(find(vid[ix[t]]));
      islands += roots.size; triangles += ix.length / 3;
      if (ix.length / 3 >= 64 && ix.length / 3 / roots.size < FRAG_TRIS) fragmented++;
    }
  console.log(JSON.stringify({primitives, missing, outOfRange, islands, triangles, fragmented}));
} else if (mode === 'plain') {
  clearCompression(doc);
  await io.write(output, doc);
} else {
  throw new Error('mode must be check or plain');
}
