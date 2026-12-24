// 제품 LOD1·LOD2(텍스처 없이 저장, extras.archisketch.texturesFrom = 'LOD0')에 같은 버전 LOD0 의 재질과 텍스처를 붙인다.
// 베이크·에디터·뷰어 어디서 LOD1·LOD2 를 쓰든 이 규칙 하나로 붙인다. 재질은 하나도 비지 않는다:
//   1) 같은 재질 번호(glb_geo_only.mjs 는 재질 순서를 바꾸지 않는다) 이고 이름도 같으면 그것
//   2) 아니면 같은 이름의 LOD0 재질
//   3) 그래도 없으면 같은 메쉬·같은 조각 번호의 LOD0 재질, 마지막으로 LOD0 첫 재질 (경고로 센다)
// 형상·UV(라이트맵 UV2 포함)는 LOD1/LOD2 그대로다.
//
//   node pipeline/glb_attach_lod0.mjs <lod.glb> <lod0.glb> <out.glb>   (EB_LOD_TOOL = glb-lod-optimizer 체크아웃)
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [lodPath, lod0Path, output] = process.argv.slice(2);
if (!lodPath || !lod0Path || !output) throw new Error('usage: glb_attach_lod0.mjs lod.glb lod0.glb out.glb');
const tool = process.env.EB_LOD_TOOL;
if (!tool) throw new Error('EB_LOD_TOOL is not set');
const { createIO } = await import(pathToFileURL(path.join(tool, 'src/io.js')).href);
const { copyToDocument, prune } = await import(pathToFileURL(path.join(tool, 'node_modules/@gltf-transform/functions/dist/index.js')).href);

const io = await createIO();
const doc = await io.read(lodPath);
const src = await io.read(lod0Path);
const srcMats = src.getRoot().listMaterials();
if (!srcMats.length) throw new Error('LOD0 has no materials');
const byName = new Map();
for (const m of srcMats) if (!byName.has(m.getName())) byName.set(m.getName(), m);
// LOD0 material of each mesh / primitive position, for a LOD material that matches neither by number nor by name
const srcPrim = new Map();
for (const mesh of src.getRoot().listMeshes()) mesh.listPrimitives().forEach((p, i) => srcPrim.set(`${mesh.getName()}#${i}`, p.getMaterial()));

const lodMats = doc.getRoot().listMaterials();
const pick = new Map();
const stats = { byIndex: 0, byName: 0, byPrimitive: 0, first: 0 };
lodMats.forEach((m, i) => {
  if (srcMats[i] && srcMats[i].getName() === m.getName()) { pick.set(m, srcMats[i]); stats.byIndex++; }
  else if (byName.has(m.getName())) { pick.set(m, byName.get(m.getName())); stats.byName++; }
});
const needed = [...new Set(pick.values())];
for (const mesh of doc.getRoot().listMeshes()) mesh.listPrimitives().forEach((p, i) => {
  const m = p.getMaterial();
  if (m && pick.has(m)) return;
  const alt = srcPrim.get(`${mesh.getName()}#${i}`);
  if (alt) stats.byPrimitive++; else stats.first++;
  p.setMaterial(null);
  p.setExtras({ ...p.getExtras(), __lod0Material: srcMats.indexOf(alt || srcMats[0]) });
  if (!needed.includes(alt || srcMats[0])) needed.push(alt || srcMats[0]);
});
const map = copyToDocument(doc, src, needed);   // LOD0 materials with their textures, images, samplers, extensions
for (const mesh of doc.getRoot().listMeshes()) for (const p of mesh.listPrimitives()) {
  const m = p.getMaterial();
  if (m && pick.has(m)) p.setMaterial(map.get(pick.get(m)));
  const k = p.getExtras().__lod0Material;
  if (k !== undefined) {
    p.setMaterial(map.get(srcMats[k]));
    const { __lod0Material, ...rest } = p.getExtras();
    p.setExtras(rest);
  }
}
for (const m of lodMats) m.dispose();
const extras = { ...doc.getRoot().getExtras() };
extras.archisketch = { ...(extras.archisketch || {}), texturesFrom: 'attached', attached: stats };
doc.getRoot().setExtras(extras);
await doc.transform(prune({ propertyTypes: ['material', 'texture', 'sampler'] }));
await io.write(output, doc);
const untextured = doc.getRoot().listMeshes().flatMap((x) => x.listPrimitives()).filter((p) => !p.getMaterial()).length;
if (untextured) throw new Error(`${untextured} primitives without a material`);
console.log(JSON.stringify(stats));
