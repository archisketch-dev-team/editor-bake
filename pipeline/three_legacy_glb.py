"""Old three.js JSON model (io_three 'Geometry' format 3) -> one GLB, so the LOD tool can take it.

Some old products have only this file: renderAsset and editorAsset are .../<name>.json and the editor reads it with
its own legacy loader (prod 2026-12-18: a hair dryer). three.js dropped this loader (JSONLoader,
r99), so it is read here: vertices / normals / uvs as flat lists, and 'faces' as a stream where each face starts with a
bit mask that says what follows (three.js JSONLoader parseModel):
  1 quad, 2 material index, 4 face uv, 8 face-vertex uvs, 16 face normal, 32 face-vertex normals,
  64 face color, 128 face-vertex colors.
Materials keep colorDiffuse, opacity and mapDiffuse (a file next to the JSON; .dds is read with Pillow). Files on the
CDN may be stored gzip-compressed, so a gzip header is undone first. One primitive per material, indexed triangles.

UV: three.js flips ordinary images on upload (flipY) but not compressed ones (DDS), so v becomes 1 - v for PNG / JPEG
maps only. A face without normals gets its face normal.

  python3 three_legacy_glb.py model.json out.glb [texture folder]
"""
import gzip
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

QUAD, MATERIAL, FACE_UV, FACE_VERTEX_UV, FACE_NORMAL, FACE_VERTEX_NORMAL, FACE_COLOR, FACE_VERTEX_COLOR = \
    1, 2, 4, 8, 16, 32, 64, 128


def ungzip(data):
    return gzip.decompress(data) if data[:2] == b'\x1f\x8b' else data


def is_legacy(doc):
    meta = doc.get('metadata') or {}
    return isinstance(doc.get('faces'), list) and isinstance(doc.get('vertices'), list) \
        and meta.get('type', 'Geometry') == 'Geometry' and int(meta.get('version', 3)) <= 3


def parse_faces(doc):
    """[(material, [(vertex, uv or None, normal or None) x 3])] triangles; a quad becomes two."""
    faces, layers = doc['faces'], len([layer for layer in doc.get('uvs') or [] if layer])
    out, i = [], 0
    while i < len(faces):
        kind = faces[i]
        i += 1
        count = 4 if kind & QUAD else 3
        verts = faces[i:i + count]
        i += count
        material = 0
        if kind & MATERIAL:
            material = faces[i]
            i += 1
        if kind & FACE_UV:
            i += layers
        uvs = [None] * count
        if kind & FACE_VERTEX_UV:
            for layer in range(layers):
                if layer == 0:
                    uvs = faces[i:i + count]
                i += count
        normals = [None] * count
        if kind & FACE_NORMAL:
            normals = [faces[i]] * count
            i += 1
        if kind & FACE_VERTEX_NORMAL:
            normals = faces[i:i + count]
            i += count
        if kind & FACE_COLOR:
            i += 1
        if kind & FACE_VERTEX_COLOR:
            i += count
        corners = list(zip(verts, uvs, normals))
        out.append((material, corners[:3]))
        if count == 4:
            out.append((material, [corners[0], corners[2], corners[3]]))
    if i != len(faces):
        raise ValueError('three.js JSON faces do not parse')
    return out


def load_texture(name, folder, read):
    """(PNG bytes, flip v, has alpha) of a map, or None when it cannot be read."""
    try:
        data = ungzip(read(name) if read else (Path(folder) / name).read_bytes())
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as error:   # noqa: BLE001 - the model is kept with its colour only
        print(f'three.js JSON: texture {name} not used ({error})', file=sys.stderr)
        return None
    flip = image.format != 'DDS'
    alpha = image.mode in ('RGBA', 'LA', 'PA') and image.getchannel('A').getextrema()[0] < 255
    buffer = io.BytesIO()
    image.convert('RGBA' if alpha else 'RGB').save(buffer, format='PNG')
    return buffer.getvalue(), flip, alpha


def convert(doc, read=None, folder='.'):
    """GLB bytes of a three.js JSON format 3 model. read(name) -> bytes of a file next to the JSON (or a folder)."""
    if not is_legacy(doc):
        raise ValueError('not a three.js JSON format 3 model')
    scale = 1.0 / float(doc['scale']) if doc.get('scale') else 1.0
    positions = np.asarray(doc['vertices'], dtype=np.float64).reshape(-1, 3) * scale
    normals = np.asarray(doc.get('normals') or [], dtype=np.float64).reshape(-1, 3)
    uvs = np.asarray((doc.get('uvs') or [[]])[0] or [], dtype=np.float64).reshape(-1, 2)
    materials = doc.get('materials') or [{}]
    textures = {}
    for index, material in enumerate(materials):
        if material.get('mapDiffuse'):
            textures[index] = load_texture(material['mapDiffuse'], folder, read)

    groups = {}
    for material, corners in parse_faces(doc):
        groups.setdefault(material if material < len(materials) else 0, []).append(corners)

    chunks, views, accessors, meshes_prims = [], [], [], []

    def add_view(data, target=None):
        offset = sum(len(c) for c in chunks)
        chunks.append(data + b'\0' * (-len(data) % 4))
        views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(data), **({'target': target} if target else {})})
        return len(views) - 1

    def add(array, target, component, kind, minmax=False):
        accessor = {'bufferView': add_view(np.ascontiguousarray(array).tobytes(), target),
                    'componentType': component, 'count': len(array), 'type': kind}
        if minmax:
            accessor['min'], accessor['max'] = array.min(axis=0).tolist(), array.max(axis=0).tolist()
        accessors.append(accessor)
        return len(accessors) - 1

    gltf_materials, images, gltf_textures = [], [], []
    for material in sorted(groups):
        tris = groups[material]
        texture = textures.get(material)
        flip = texture[1] if texture else True
        table, pos, nrm, tex, index = {}, [], [], [], []
        for corners in tris:
            pts = positions[[c[0] for c in corners]]
            face_n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            length = np.linalg.norm(face_n)
            face_n = face_n / length if length > 0 else np.array([0.0, 0.0, 1.0])
            for vertex, uv, normal in corners:
                key = (vertex, uv, normal)
                if key not in table:
                    table[key] = len(pos)
                    pos.append(positions[vertex])
                    n = normals[normal] if normal is not None and normal < len(normals) else face_n
                    ln = np.linalg.norm(n)
                    nrm.append(n / ln if ln > 0 else face_n)
                    u, v = uvs[uv] if uv is not None and uv < len(uvs) else (0.0, 0.0)
                    tex.append((u, 1.0 - v if flip else v))
                index.append(table[key])
        attributes = {'POSITION': add(np.asarray(pos, np.float32), 34962, 5126, 'VEC3', True),
                      'NORMAL': add(np.asarray(nrm, np.float32), 34962, 5126, 'VEC3')}
        if uvs.size:
            attributes['TEXCOORD_0'] = add(np.asarray(tex, np.float32), 34962, 5126, 'VEC2')
        indices = add(np.asarray(index, np.uint32), 34963, 5125, 'SCALAR')

        spec = materials[material]
        color = [float(c) for c in (spec.get('colorDiffuse') or [1, 1, 1])[:3]]
        opacity = float(spec.get('opacity', 1))
        pbr = {'baseColorFactor': color + [opacity], 'metallicFactor': 0.0, 'roughnessFactor': 0.8}
        out = {'name': spec.get('DbgName') or f'material_{material}', 'pbrMetallicRoughness': pbr}
        if texture:
            images.append({'bufferView': add_view(texture[0]), 'mimeType': 'image/png'})
            gltf_textures.append({'source': len(images) - 1, 'sampler': 0})
            pbr['baseColorTexture'] = {'index': len(gltf_textures) - 1}
            pbr['baseColorFactor'] = [1.0, 1.0, 1.0, opacity]
        if opacity < 1:
            out['alphaMode'] = 'BLEND'
        elif texture and texture[2]:
            out['alphaMode'], out['alphaCutoff'] = 'MASK', 0.5
        if spec.get('doubleSided'):
            out['doubleSided'] = True
        gltf_materials.append(out)
        meshes_prims.append({'attributes': attributes, 'indices': indices, 'material': len(gltf_materials) - 1,
                             'mode': 4})

    if not meshes_prims:
        raise ValueError('three.js JSON model has no faces')
    binary = b''.join(chunks)
    gltf = {'asset': {'version': '2.0', 'generator': 'editor-bake three_legacy_glb.py'},
            'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0, 'name': 'model'}],
            'meshes': [{'name': 'model', 'primitives': meshes_prims}], 'materials': gltf_materials,
            'accessors': accessors, 'bufferViews': views, 'buffers': [{'byteLength': len(binary)}]}
    if images:
        gltf.update(images=images, textures=gltf_textures,
                    samplers=[{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}])
    text = json.dumps(gltf, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    return (struct.pack('<III', 0x46546C67, 2, 28 + len(text) + len(binary))
            + struct.pack('<II', len(text), 0x4E4F534A) + text
            + struct.pack('<II', len(binary), 0x004E4942) + binary)


def main():
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    folder = Path(sys.argv[3]) if len(sys.argv) > 3 else source.parent
    target.write_bytes(convert(json.loads(ungzip(source.read_bytes())), folder=folder))


if __name__ == '__main__':
    main()
