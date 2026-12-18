"""three_legacy_glb.py: old three.js JSON (format 3) -> GLB for the product LOD tool."""
import gzip
import io
import json
import struct
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))

import product_lod_s3 as lod  # noqa: E402
import three_legacy_glb as t  # noqa: E402


def read_glb(data):
    assert data[:4] == b'glTF'
    length = struct.unpack('<I', data[12:16])[0]
    doc = json.loads(data[20:20 + length])
    binary = data[20 + length + 8:]
    return doc, binary


def accessor(doc, binary, index, fmt):
    acc = doc['accessors'][index]
    view = doc['bufferViews'][acc['bufferView']]
    size = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3}[acc['type']]
    raw = binary[view['byteOffset']:view['byteOffset'] + view['byteLength']]
    values = struct.unpack(f'<{acc["count"] * size}{fmt}', raw)
    return [values[i:i + size] for i in range(0, len(values), size)]


def model(**extra):
    # a quad (material 0, face-vertex uvs + normals) and a triangle (material 1, one face normal, no uvs)
    return {'metadata': {'version': 3, 'type': 'Geometry'},
            'vertices': [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1],
            'normals': [0, 0, 2, 1, 0, 0],
            'uvs': [[0, 0, 1, 0, 1, 1, 0, 1]],
            'faces': [1 | 2 | 8 | 32, 0, 1, 2, 3, 0, 0, 1, 2, 3, 0, 0, 0, 0,
                      2 | 16, 0, 1, 4, 1, 1],
            'materials': [{'DbgName': 'body', 'colorDiffuse': [1, 0, 0], 'mapDiffuse': 'body.png'},
                          {'DbgName': 'glass', 'colorDiffuse': [0, 0, 1], 'opacity': 0.5}], **extra}


def png(alpha=255):
    buffer = io.BytesIO()
    Image.new('RGBA', (4, 4), (10, 20, 30, alpha)).save(buffer, format='PNG')
    return buffer.getvalue()


def test_faces_become_indexed_triangles_per_material():
    doc, binary = read_glb(t.convert(model(), read=lambda name: png()))
    prims = doc['meshes'][0]['primitives']
    assert [doc['materials'][p['material']]['name'] for p in prims] == ['body', 'glass']
    quad, tri = prims
    assert len(accessor(doc, binary, quad['indices'], 'I')) == 6          # quad -> 2 triangles
    assert len(accessor(doc, binary, quad['attributes']['POSITION'], 'f')) == 4
    normals = accessor(doc, binary, quad['attributes']['NORMAL'], 'f')
    assert all(abs(sum(c * c for c in n) - 1) < 1e-6 for n in normals)  # (0, 0, 2) is normalised
    # a PNG map is flipped by three.js on upload, so v becomes 1 - v
    uvs = accessor(doc, binary, quad['attributes']['TEXCOORD_0'], 'f')
    assert uvs[0] == (0.0, 1.0) and uvs[2] == (1.0, 0.0)
    # the triangle's single face normal on all three corners
    tri_normals = accessor(doc, binary, tri['attributes']['NORMAL'], 'f')
    assert tri_normals == [(1.0, 0.0, 0.0)] * 3


def test_materials_keep_texture_colour_and_opacity():
    doc, _ = read_glb(t.convert(model(), read=lambda name: png()))
    body, glass = doc['materials']
    assert body['pbrMetallicRoughness']['baseColorTexture'] == {'index': 0}
    assert doc['images'][0]['mimeType'] == 'image/png'
    assert 'alphaMode' not in body
    assert glass['pbrMetallicRoughness']['baseColorFactor'] == [0.0, 0.0, 1.0, 0.5]
    assert glass['alphaMode'] == 'BLEND'


def test_gzip_texture_and_cut_out_alpha():
    doc, _ = read_glb(t.convert(model(), read=lambda name: gzip.compress(png(alpha=0))))
    assert doc['materials'][0]['alphaMode'] == 'MASK'


def test_unreadable_texture_keeps_the_colour():
    def missing(name):
        raise FileNotFoundError(name)
    doc, _ = read_glb(t.convert(model(), read=missing))
    assert 'images' not in doc
    assert doc['materials'][0]['pbrMetallicRoughness']['baseColorFactor'] == [1.0, 0.0, 0.0, 1.0]


def test_scale_and_rejects():
    doc, binary = read_glb(t.convert(model(scale=10), read=lambda name: png()))
    positions = accessor(doc, binary, doc['meshes'][0]['primitives'][0]['attributes']['POSITION'], 'f')
    assert max(c for p in positions for c in p) == pytest.approx(0.1)
    with pytest.raises(ValueError, match='format 3'):
        t.convert({'metadata': {'version': 4.5, 'type': 'Object'}, 'object': {}})
    with pytest.raises(ValueError, match='do not parse'):
        t.convert({**model(), 'faces': [0, 1, 2]})


def test_lod_source_accepts_three_json_and_skips_the_gltf_precheck():
    assert lod.source_asset('https://resources.archisketch.com/product/P/3d/high/a.json') == \
        ('archisketch-resources', 'product/P/3d/high/a.json')
    with pytest.raises(ValueError):
        lod.source_asset('https://resources.archisketch.com/product/P/a.fbx')
    assert lod.precheck_source(None, 'b', 'product/P/3d/high/a.json', {}) == ''
