// TEXCOORD_2 이상을 지운다. lod_v2.js 에 넘길 에디터 모델 GLB 에 쓴다(product_lod_s3.py editor_geometry).
//
//   node pipeline/glb_two_uvs.mjs <in.glb> <out.glb>   (EB_LOD_TOOL = glb-lod-optimizer 체크아웃)
//
// 왜(2026-12-28): lod_v2.js 의 editor 모드는 TEXCOORD_1 을 지운다. 뒤에 UV 가 남으면 번호가 끊긴 glTF 가 되어 자기 결과를
// 거절하고, UV 가 셋 이상인 모델은 에디터 단계가 말없이 안 생겼다. UV 둘 이하면 out 을 쓰지 않는다(결과가 그대로다).
// 최적화 도구(glb-lod-optimizer)는 고치지 않는다: 그 파일 해시가 저장한 LOD 이름이라 모두 다시 만들게 된다.
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [input, output] = process.argv.slice(2);
if (!input || !output) throw new Error('usage: glb_two_uvs.mjs in.glb out.glb');
const tool = process.env.EB_LOD_TOOL;
if (!tool) throw new Error('EB_LOD_TOOL is not set');
const { createIO } = await import(pathToFileURL(path.join(tool, 'src/io.js')).href);

const io = await createIO();
const doc = await io.read(input);
let removed = 0;
for (const mesh of doc.getRoot().listMeshes()) for (const prim of mesh.listPrimitives()) {
  for (const name of prim.listSemantics()) {
    if (name.startsWith('TEXCOORD_') && Number(name.slice(9)) >= 2) { prim.setAttribute(name, null); removed++; }
  }
}
if (removed) await io.write(output, doc);
console.log(JSON.stringify({ removed }));
