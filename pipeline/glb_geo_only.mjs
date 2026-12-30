// 제품 LOD 의 형상 전용 판(<버전>.geo1.glb, product_lod_s3.py GEO_STEP)을 만든다: 텍스처·이미지를 모두 빼고 재질은 이름과 값(색·거칠기·금속·
// 투명 방식·양면)만 남긴다. 에디터는 이미 KTX2 에디터 모델(editorAsset)을 불러와 같은 이름의 재질을 갖고 있으므로,
// LOD 를 쓸 때는 이 파일의 형상에 에디터 재질을 이름으로 붙인다. 텍스처를 두 번 받지 않고, PNG 대신 KTX2 가 그대로 쓰인다.
//
//   node pipeline/glb_geo_only.mjs <in.glb> <out.glb> [--no-quantize]   (EB_LOD_TOOL = glb-lod-optimizer 체크아웃, 그 안의 의존성을 쓴다)
// --no-quantize: 형상은 실수 그대로 두고 텍스처만 뺀다. 제품 LOD1·LOD2 저장본(product_lod_s3.py)이 이것이다: 텍스처는 LOD0 의
// 같은 이름 재질에서 가져다 쓰고, 라이트맵 UV2(TEXCOORD_1)는 정밀도를 잃지 않는다.
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const args = process.argv.slice(2);
const noQuantize = args.includes('--no-quantize');
const [input, output] = args.filter((a) => !a.startsWith('--'));
if (!input || !output) throw new Error('usage: glb_geo_only.mjs in.glb out.glb [--no-quantize]');
const tool = process.env.EB_LOD_TOOL;
if (!tool) throw new Error('EB_LOD_TOOL is not set');
const { createIO } = await import(pathToFileURL(path.join(tool, 'src/io.js')).href);
const { prune, quantize } = await import(pathToFileURL(path.join(tool, 'node_modules/@gltf-transform/functions/dist/index.js')).href);
const { EXTMeshoptCompression } = await import(pathToFileURL(path.join(tool, 'node_modules/@gltf-transform/extensions/dist/index.js')).href);

const io = await createIO();
const doc = await io.read(input);
const root = doc.getRoot();
// 빈 장면은 glTF 규칙 위반이라 lod_v2.js 가 파일 전체를 거절한다(운영 2026-12-28 의자: 에디터 LOD 가 하나도 안 만들어졌다).
for (const s of root.listScenes()) if (!s.listChildren().length) s.dispose();
for (const m of root.listMaterials()) {
  m.setExtras({});  // GLB 재질에 따로 들어 있는 원본 이미지도 형상 파일에서 뺀다.
  m.setBaseColorTexture(null).setNormalTexture(null).setOcclusionTexture(null)
    .setEmissiveTexture(null).setMetallicRoughnessTexture(null);
  for (const ext of m.listExtensions()) ext.dispose();   // 투과·클리어코트 등 확장도 텍스처를 들고 있어 뺀다(에디터 재질이 대신한다)
}
// 문서에 등록된 재질 확장도 지운다(안 지우면 extensionsRequired 에 남아 읽는 쪽에 그 기능을 요구한다).
for (const ext of doc.getRoot().listExtensionsUsed()) if (ext.extensionName.startsWith('KHR_materials_')) ext.dispose();
for (const t of root.listTextures()) t.dispose();
await doc.transform(prune({ propertyTypes: ['texture', 'sampler'] }));
// 보기 전용이라 형상을 양자화한다(KHR_mesh_quantization): 위치 14비트(5 m 가구에서 약 0.3 mm), 법선 10비트, UV 12비트.
// - 위치 보정값은 노드 이동·스케일로 들어간다. 재질을 붙이는 쪽은 길이 값(투과 두께 thickness)을 그 스케일로 나눠야 한다.
// - [0,1] 밖의 UV(반복 텍스처)는 라이브러리가 양자화하지 않고 실수로 둔다(재질의 반복은 그대로 맞는다).
// - 이미 정수인 위치는 노드 보정이 겹칠 수 있어 그런 파일은 양자화하지 않는다(LOD 도구는 실수 위치만 내보낸다).
// 베이크는 이 파일을 쓰지 않는다(라이트맵 UV2 는 원래 LOD 파일 그대로).
const floatPositions = root.listMeshes().every((m) => m.listPrimitives().every((p) => p.getAttribute('POSITION')?.getComponentSize() === 4));
// 읽는 쪽에 알린다: 이 파일에는 텍스처가 없고, 같은 이름의 재질 텍스처를 어디서 가져와야 하는지.
//   --no-quantize(제품 LOD1·LOD2 저장본): 같은 버전의 LOD0 파일 / 형상 판: 에디터 모델(editorAsset)
root.setExtras({ ...root.getExtras(), archisketch: { texturesFrom: noQuantize ? 'LOD0' : 'editorAsset', bindBy: 'materialName' } });
if (floatPositions && !noQuantize) await doc.transform(quantize({ quantizePosition: 14, quantizeNormal: 10, quantizeTexcoord: 12 }));
// 에디터가 내려받는 형상 판은 meshopt 로 압축한다(바이트만 줄고 정점 값은 그대로). 압축 없이 두면 Draco 원본보다 컸다
// (2026-12-30 운영 실측: LOD2 35종 25.0 MB, 원본 10.4 MB). 렌더 쪽 LOD1·2(--no-quantize)는 그대로 둔다.
if (!noQuantize) doc.createExtension(EXTMeshoptCompression).setRequired(true);
await io.write(output, doc);
const n = root.listMeshes().reduce((s, m) => s + m.listPrimitives().length, 0);
console.log(JSON.stringify({ materials: root.listMaterials().map((m) => m.getName()), primitives: n }));
