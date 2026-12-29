// 같은 자리에 겹쳐 쌓인 삼각형을 하나만 남긴다. 제품 LOD1·LOD2 를 만들기 전에 LOD0 사본에 쓴다(product_lod_s3.py).
//
//   node pipeline/glb_unstack.mjs <in.glb> <out.glb>   (EB_LOD_TOOL = glb-lod-optimizer 체크아웃)
//
// 왜(2026-12-28): 원본에 똑같은 면이 2~4 겹 있는 모델(침대 매트리스, 1인 소파)은, 줄일 때 겹마다 다르게 접혀 겹끼리
// 어긋난다. 렌더에서 튀어나온 겹과 가려진 겹이 밝고 어두운 조각으로 보인다(표본 398 개 중 3 개, 면의 100 % 가 겹침).
// 2026-12-29: 세 점의 자리만 같으면 감긴 방향과 무늬가 달라도 지운다(아래 설명). 투명·구멍 재질은 건드리지 않는다.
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
// 같은 메시 안에서 세 점의 자리가 같은 불투명 면은 하나만 남긴다. 감긴 방향, 텍스처 좌표, 재질이 달라도 지운다
// (2026-12-29: 같은 자리에 검은 겹과 밝은 겹을 쌓은 모델은 어느 쪽이 앞인지 그리기마다 달라 검게 보였다).
// 투명·구멍 재질(BLEND, MASK)은 무늬를 덧댄 것일 수 있어 겹침으로 세지 않는다.
// 남기는 겹은 더 밝은 재질(기본색 곱) 쪽이고, 같으면 먼저 나온 쪽이다.
const SCALE = 1e5;
const luminance = (prim) => {
  const c = prim.getMaterial()?.getBaseColorFactor() ?? [1, 1, 1, 1];
  return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
};
let removed = 0, total = 0;
const done = new Set();   // 같은 primitive 를 여러 메시가 함께 쓰면 한 번만
for (const mesh of doc.getRoot().listMeshes()) {
  const prims = mesh.listPrimitives().filter((prim) =>
    !done.has(prim) && prim.getMode() === 4 && prim.getAttribute('POSITION') && prim.getIndices());
  prims.forEach((prim) => done.add(prim));
  const opaque = (prim) => (prim.getMaterial()?.getAlphaMode() ?? 'OPAQUE') === 'OPAQUE';
  const order = [...prims].sort((a, b) => (opaque(b) - opaque(a)) || (luminance(b) - luminance(a)));
  const seen = new Set();
  for (const prim of order) {
    const position = prim.getAttribute('POSITION'), indices = prim.getIndices();
    const corner = Array.from({ length: position.getCount() }, (_, i) =>
      position.getElement(i, []).map((v) => Math.round(v * SCALE)).join(','));
    const source = indices.getArray();
    const kept = [];
    for (let t = 0; t + 2 < source.length; t += 3) {
      const tri = [source[t], source[t + 1], source[t + 2]];
      const key = tri.map((i) => corner[i]).sort().join(';');
      // 한 점이 겹친 퇴화 면은 겹침이 아니므로 그대로 둔다
      if (opaque(prim) && new Set(tri.map((i) => corner[i])).size === 3) {
        if (seen.has(key)) continue;
        seen.add(key);
      }
      kept.push(...tri);
    }
    total += source.length / 3;
    if (kept.length === source.length) continue;
    removed += (source.length - kept.length) / 3;
    if (!kept.length) prim.dispose();   // 통째로 겹친 조각은 빈 primitive 로 남기지 않는다
    else prim.setIndices(indices.clone().setArray(new source.constructor(kept)));
  }
}
if (removed) await io.write(output, doc);
console.log(JSON.stringify({ removed, triangles: total }));
