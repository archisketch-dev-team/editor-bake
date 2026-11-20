// Inspect or decompress a GLB for the product UV2 step.
//   node glb_uv2.mjs check in.glb            -> JSON {primitives, missing}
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
  let primitives = 0, missing = 0, outOfRange = 0;
  for (const mesh of doc.getRoot().listMeshes())
    for (const prim of mesh.listPrimitives()) {
      if (prim.getMode() !== 4) continue;
      primitives++;
      const uv = prim.getAttribute('TEXCOORD_1');
      if (!uv) { missing++; continue; }
      const a = uv.getArray();
      for (let i = 0; i < a.length; i++) if (!(a[i] >= -1e-4 && a[i] <= 1 + 1e-4)) { outOfRange++; break; }
    }
  console.log(JSON.stringify({primitives, missing, outOfRange}));
} else if (mode === 'plain') {
  clearCompression(doc);
  await io.write(output, doc);
} else {
  throw new Error('mode must be check or plain');
}
