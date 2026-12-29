"""glb_unstack.mjs: 같은 자리에 쌓인 불투명 면은 밝은 쪽 하나만 남기고, 투명 덧댐은 남긴다."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

TOOL = Path(os.environ.get('EB_LOD_TOOL', ''))
pytestmark = pytest.mark.skipif(not (TOOL / 'src/io.js').is_file() or not shutil.which('node'),
                                reason='glb-lod-optimizer 체크아웃(EB_LOD_TOOL)이 없다')

MAKE = """
import {pathToFileURL} from 'node:url';
import path from 'node:path';
const tool=process.env.EB_LOD_TOOL;
const {createIO}=await import(pathToFileURL(path.join(tool,'src/io.js')).href);
const {Document}=await import(pathToFileURL(path.join(tool,'node_modules/@gltf-transform/core/dist/index.js')).href);
const d=new Document(), b=d.createBuffer();
const mk=(col,mode,ind)=>d.createPrimitive()
  .setMaterial(d.createMaterial().setBaseColorFactor(col).setAlphaMode(mode))
  .setAttribute('POSITION',d.createAccessor().setType('VEC3').setArray(new Float32Array([0,0,0,1,0,0,0,1,0,1,1,0])).setBuffer(b))
  .setIndices(d.createAccessor().setType('SCALAR').setArray(new Uint16Array(ind)).setBuffer(b));
// 검은 겹(통째로 겹침), 밝은 겹, 밝은 겹의 뒷면(반대로 감김), 투명 덧댐
const mesh=d.createMesh('m').addPrimitive(mk([0,0,0,1],'OPAQUE',[0,1,2,1,3,2]))
  .addPrimitive(mk([.8,.7,.5,1],'OPAQUE',[0,1,2,1,3,2,0,2,1])).addPrimitive(mk([1,1,1,1],'BLEND',[0,1,2]));
d.createScene().addChild(d.createNode().setMesh(mesh));
await io.write(process.argv[2], d); // createIO() 는 아래 줄에서
""".replace('await io.write', 'await (await createIO()).write')
COUNT = """
import {pathToFileURL} from 'node:url';
import path from 'node:path';
const {createIO}=await import(pathToFileURL(path.join(process.env.EB_LOD_TOOL,'src/io.js')).href);
const d=await (await createIO()).read(process.argv[2]);
console.log(JSON.stringify(d.getRoot().listMeshes()[0].listPrimitives().map((p)=>p.getIndices().getCount()/3)));
"""


def test_overlapping_opaque_layers_keep_the_bright_one(tmp_path):
    env = {**os.environ, 'EB_LOD_TOOL': str(TOOL)}
    (tmp_path / 'make.mjs').write_text(MAKE)
    (tmp_path / 'count.mjs').write_text(COUNT)
    src, out = tmp_path / 'in.glb', tmp_path / 'out.glb'
    subprocess.run(['node', str(tmp_path / 'make.mjs'), str(src)], check=True, env=env)
    done = subprocess.run(['node', str(Path(__file__).parents[1] / 'pipeline/glb_unstack.mjs'), str(src), str(out)],
                          check=True, capture_output=True, text=True, env=env)
    assert json.loads(done.stdout.splitlines()[-1]) == {'removed': 2, 'triangles': 6}
    counts = subprocess.run(['node', str(tmp_path / 'count.mjs'), str(out)], check=True, capture_output=True,
                            text=True, env=env).stdout
    assert json.loads(counts) == [3, 1]   # 검은 겹은 사라지고, 밝은 겹(뒷면 포함)과 투명 덧댐이 남는다
