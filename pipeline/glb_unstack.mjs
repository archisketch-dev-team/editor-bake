// 같은 자리에 겹쳐 쌓인 삼각형을 하나만 남긴다. 제품 LOD1·LOD2 를 만들기 전에 LOD0 사본에 쓴다(product_lod_s3.py).
//
//   node pipeline/glb_unstack.mjs <in.glb> <out.glb>   (EB_LOD_TOOL = glb-lod-optimizer 체크아웃)
//
// 왜(2026-12-28): 원본에 똑같은 면이 2~4 겹 있는 모델(침대 매트리스, 1인 소파)은, 줄일 때 겹마다 다르게 접혀 겹끼리
// 어긋난다. 렌더에서 튀어나온 겹과 가려진 겹이 밝고 어두운 조각으로 보인다(표본 398 개 중 3 개, 면의 100 % 가 겹침).
// 세 점의 자리와 감긴 방향, 텍스처 좌표가 모두 같은 면만 지운다. 반대로 감긴 뒷면과 다른 무늬를 덧댄 면은 남긴다.
// 지운 것이 없으면 out 을 쓰지 않는다(그런 모델의 결과는 바이트까지 그대로다).
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [input, output] = process.argv.slice(2);
if (!input || !output) throw new Error('usage: glb_unstack.mjs in.glb out.glb');
const tool = process.env.EB_LOD_TOOL;
if (!tool) throw new Error('EB_LOD_TOOL is not set');
const { createIO } = await import(pathToFileURL(path.join(tool, 'src/io.js')).href);

const io = await createIO();
const doc = await io.read(input);
let removed = 0, total = 0;
const done = new Set();   // 같은 primitive 를 여러 메시가 함께 쓰면 한 번만
for (const mesh of doc.getRoot().listMeshes()) for (const prim of mesh.listPrimitives()) {
  const position = prim.getAttribute('POSITION'), indices = prim.getIndices();
  if (done.has(prim) || prim.getMode() !== 4 || !position || !indices) continue;
  done.add(prim);
  const uv = prim.getAttribute('TEXCOORD_0');
  const corner = Array.from({ length: position.getCount() }, (_, i) =>
    `${position.getElement(i, [])}|${uv ? uv.getElement(i, []) : ''}`);
  const source = indices.getArray();
  const kept = [], seen = new Set();
  for (let t = 0; t + 2 < source.length; t += 3) {
    const tri = [source[t], source[t + 1], source[t + 2]];
    const keys = tri.map((i) => corner[i]);
    // 감긴 방향을 지키며 가장 앞선 점부터 읽는다
    const first = keys.indexOf([...keys].sort()[0]);
    const key = [0, 1, 2].map((n) => keys[(first + n) % 3]).join(';');
    if (seen.has(key)) continue;
    seen.add(key);
    kept.push(...tri);
  }
  total += source.length / 3;
  if (kept.length === source.length) continue;
  removed += (source.length - kept.length) / 3;
  prim.setIndices(indices.clone().setArray(new source.constructor(kept)));
}
if (removed) await io.write(output, doc);
console.log(JSON.stringify({ removed, triangles: total }));
