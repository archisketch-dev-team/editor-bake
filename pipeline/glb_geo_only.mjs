// 제품 LOD 의 형상 전용 판(<버전>.geo1.glb, product_lod_s3.py GEO_STEP)을 만든다: 텍스처·이미지를 모두 빼고 재질은 이름과 값(색·거칠기·금속·
// 투명 방식·양면)만 남긴다. 에디터는 이미 KTX2 에디터 모델(editorAsset)을 불러와 같은 이름의 재질을 갖고 있으므로,
// LOD 를 쓸 때는 이 파일의 형상에 에디터 재질을 이름으로 붙인다. 텍스처를 두 번 받지 않고, PNG 대신 KTX2 가 그대로 쓰인다.
//
//   node pipeline/glb_geo_only.mjs <in.glb> <out.glb>     (EB_LOD_TOOL = glb-lod-optimizer 체크아웃, 그 안의 의존성을 쓴다)
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [input, output] = process.argv.slice(2);
if (!input || !output) throw new Error('usage: glb_geo_only.mjs in.glb out.glb');
const tool = process.env.EB_LOD_TOOL;
if (!tool) throw new Error('EB_LOD_TOOL is not set');
const { createIO } = await import(pathToFileURL(path.join(tool, 'src/io.js')).href);
const { prune, quantize } = await import(pathToFileURL(path.join(tool, 'node_modules/@gltf-transform/functions/dist/index.js')).href);

const io = await createIO();
const doc = await io.read(input);
const root = doc.getRoot();
for (const m of root.listMaterials()) {
  m.setBaseColorTexture(null).setNormalTexture(null).setOcclusionTexture(null)
    .setEmissiveTexture(null).setMetallicRoughnessTexture(null);
  for (const ext of m.listExtensions()) ext.dispose();   // 투과·클리어코트 등 확장도 텍스처를 들고 있어 뺀다(에디터 재질이 대신한다)
}
for (const t of root.listTextures()) t.dispose();
await doc.transform(prune({ propertyTypes: ['texture', 'sampler'] }));
// 보기 전용이라 형상을 양자화한다(KHR_mesh_quantization): 위치 14비트(5 m 가구에서 약 0.3 mm), 법선 10비트, UV 12비트.
// 베이크는 이 파일을 쓰지 않는다(라이트맵 UV2 는 원래 LOD 파일 그대로).
if (process.env.EB_GEO_QUANTIZE !== '0') await doc.transform(quantize({ quantizePosition: 14, quantizeNormal: 10, quantizeTexcoord: 12 }));
await io.write(output, doc);
const n = root.listMeshes().reduce((s, m) => s + m.listPrimitives().length, 0);
console.log(JSON.stringify({ materials: root.listMaterials().map((m) => m.getName()), primitives: n }));
