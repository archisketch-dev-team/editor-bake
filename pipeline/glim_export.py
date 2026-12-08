"""Blender 장면 → glim-bake 입력(scene.json + meshes.bin + sky.f32).

blender -b in.blend --python pipeline/glim_export.py -- --out DIR --uv LM [옵션]

editor-bake-Vulkan(R&D)의 scene/export_blend.py 에서 가져와 파이프라인용으로 다듬은 것이다.

- 라이트맵 UV(--uv)가 있는 메시가 라이트맵을 받는다. UDIM 타일(1001, 1002, ...)마다 GLIM 그룹 하나.
  UV가 없는 메시는 그림자만 드리운다(discard 그룹).
- 좌표는 Blender Z-up을 GLIM Y-up으로 바꾼다: (x, y, z) -> (x, z, -y). 길이 단위는 그대로(BU).
- 조명 세기는 Cycles 값에 pipeline/glim_calibration.json 계수를 곱한다(단순 방 비교로 맞춘 값).
- 정점은 Blender 루프(코너) 단위로 쓴다. 분할 노멀·UV 이음매를 그대로 유지한다.
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np

T0 = time.time()


def log(msg):
    """경과 시간과 이 프로세스 메모리(GB)를 함께 찍는다: 큰 장면에서 어디가 오래 걸리고 메모리를 먹는지 보려는 것"""
    try:
        st = dict(l.split(':', 1) for l in open('/proc/self/status') if l.startswith(('VmRSS', 'VmHWM')))
        mem = ' '.join(f'{k}={int(v.split()[0]) / 1048576:.1f}GB' for k, v in st.items())
    except OSError:
        mem = ''
    print(f'EXPORT_STEP {time.time() - T0:7.1f}s {mem} {msg}', flush=True)


def parse():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--uv', required=True, help='라이트맵 UV 이름')
    p.add_argument('--res', type=int, default=1024, help='타일 기본 해상도')
    p.add_argument('--res-map', default='', help='그룹별 해상도, 예: 1001:4096,S1002:2048 (그룹 이름 = 접두어+타일)')
    p.add_argument('--res-prefix', default='', help='그룹 접두어별 해상도, 예: S=2048,F=4096 (--res-map이 우선)')
    p.add_argument('--sheet-flip', type=int, default=1,
                   help='1이면 combined_setup.py의 양면 시트(lm_sheet: 커튼·블라인드)에 뒷면 복사본을 만들어 타일+30(B_ROWS=3)에 굽는다')
    p.add_argument('--alpha-sheet', default='',
                   help="불투명도 시트(combined_setup.py LM_ALPHA_SHEET) 경로, {tile} 자리에 타일 번호. 웹처럼 재질에서 알파를 못 읽는 "
                        "재질은 이 시트(라이트맵 UV)를 알파로 쓴다. 가구(F) 그룹만")
    p.add_argument('--group-tag', default='',
                   help='물체 이름 접두어=그룹 접두어, 예: Space_Lightmap=S,Furniture=F. 같은 UV 이름을 쓰는 물체들을 '
                        '다른 라이트맵 묶음으로 나눈다 (공간·가구를 한 번에 굽기)')
    p.add_argument('--albedo', type=int, default=255, help='흰 알베도 값(0-255)')
    p.add_argument('--calib', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'glim_calibration.json'))
    p.add_argument('--sky-size', type=int, default=64)
    p.add_argument('--world-gain', type=float, default=1.0, help='하늘 전체 배율 (editor-bake LM_WORLD_GAIN)')
    p.add_argument('--white-gain', type=float, default=1.0,
                   help='받는 면 재질 보정. 운영 BAKE_WHITE(흰 Principled, 거칠기 0.5)는 Lambert보다 어둡다(0.962, docs/results.md ③). 모든 빛과 반사 알베도에 곱한다')
    p.add_argument('--config', default='{}', help='scene.json config에 덮어쓸 JSON 문자열')
    p.add_argument('--group-opts', default='{}', help='모든 그룹에 덮어쓸 JSON (denoise, fix_seams, dilate)')
    p.add_argument('--world-pano', type=int, default=0,
                   help='>0이면 하늘을 Cycles 파노라마(가로 픽셀 수)로 찍어 큐브맵을 만든다 (절차적 하늘용). '
                        'Light Path의 Is Camera/Glossy Ray를 0으로 바꿔 확산광이 보는 하늘을 찍는다')
    p.add_argument('--sun-node', default='RE_IndependentSun_Emission',
                   help='하늘 속 태양 원반 Background 노드 이름. 있으면 끈 하늘과의 차이로 방향광을 만든다')
    return p.parse_args(argv)


A = parse()
CAL = json.load(open(A.calib))
os.makedirs(A.out, exist_ok=True)
RES_MAP = {k: int(v) for k, v in (kv.split(':') for kv in A.res_map.split(',') if kv)}
TAGS = [kv.split('=') for kv in A.group_tag.split(',') if kv]
RES_PREFIX = {k: int(v) for k, v in (kv.split('=') for kv in A.res_prefix.split(',') if kv)}
B_ROWS = 3          # combined_setup.py B_ROWS: 뒷면 시트는 UV를 3행(UDIM +30) 위로 옮긴다
FLIP_GAP = 0.002    # combined_setup.py FLIP_GAP: 뒷면 복사본은 뒤쪽으로 이만큼 띄운다


def group_res(gname, tile):
    """그룹 해상도: --res-map(이름 또는 타일) > --res-prefix(접두어) > --res"""
    return RES_MAP.get(gname, RES_MAP.get(str(tile), RES_PREFIX.get(gname[:1], A.res)))


def group_tag(name):
    return next((t for k, t in TAGS if name.startswith(k)), '')

# Blender Z-up -> GLIM Y-up
YUP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)


def yup(v):
    return (YUP @ np.asarray(v, dtype=np.float64)).tolist()


scene = bpy.context.scene
dg = bpy.context.evaluated_depsgraph_get()
stats = {'objects': 0, 'casters_only': 0, 'skipped_no_tris': 0, 'emissive_materials': [], 'alpha_materials': [],
         'portals_skipped': 0, 'lights': {}}


def surface_node(mat):
    """활성 Material Output의 Surface에 물린 노드 (없으면 None)"""
    for n in mat.node_tree.nodes:
        if n.type == 'OUTPUT_MATERIAL' and n.is_active_output and n.inputs['Surface'].links:
            return n.inputs['Surface'].links[0].from_node
    return None


def is_bsdf(n):
    return n.type == 'BSDF_PRINCIPLED' or (n.type == 'GROUP' and n.node_tree is not None
                                            and n.node_tree.name.startswith('BAKE_WHITE'))


def material_flags(mat, n):
    """발광 재질 이름만 모은다 (v1은 비발광으로 굽는다)"""
    es = n.inputs.get('Emission Strength')
    if es is not None and (es.is_linked or es.default_value > 0):
        ec = n.inputs.get('Emission Color')
        if ec is not None and (ec.is_linked or max(ec.default_value[:3]) > 0):
            stats['emissive_materials'].append(mat.name)


# ---- 재질 알파 (유리·잘라내기) ----------------------------------------------
# Cycles Principled Alpha는 확률적 투명(그림자 광선이 1-alpha만큼 통과)이다.
# GLIM 투명 메시(alpha_blend)가 같은 방식이라 알파 텍스처를 그대로 넘긴다. 굴절 투과(Transmission)는
# Cycles에서도 그림자 광선을 막으므로 transmission=0.
ALPHA_MAX = 2048            # 알파 텍스처 최대 변 길이(넘으면 건너뛰며 줄인다)
alpha_tex = []              # scene.json alphas
alpha_tex_idx = {}          # 이미지 이름 -> alphas 번호 (-1: 알파가 모두 1)
mat_alpha = {}              # 재질 이름 -> None(불투명) 또는 dict


def _srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def image_alpha(img, ch='a'):
    """이미지 한 채널을 알파 그림(R8, 0행이 위)으로 써 두고 번호를 돌려준다(-1: 모두 1이거나 읽을 수 없음).
    ch: 'a' 알파, 'r' 'g' 'b' 한 채널, 'y' 색 출력을 실수 입력에 꽂은 것(Blender 회색 변환 = 선형 휘도)"""
    key = (img.name, ch)
    if key in alpha_tex_idx:
        return alpha_tex_idx[key]
    idx = -1
    try:
        w, h = img.size
        if w > 0 and h > 0 and (ch != 'a' or (img.channels == 4 and img.alpha_mode != 'NONE')):
            px = np.empty(w * h * 4, np.float32)
            img.pixels.foreach_get(px)
            px = px.reshape(h, w, 4)
            if ch == 'a':
                a = px[..., 3]
            else:
                rgb = px[..., :3]
                if not img.is_float and img.colorspace_settings.name == 'sRGB':
                    rgb = _srgb_to_linear(rgb)
                a = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32) if ch == 'y' else rgb[..., 'rgb'.index(ch)]
            if a.min() < 0.999:
                step = max(1, math.ceil(max(w, h) / ALPHA_MAX))
                a = np.ascontiguousarray(a[::step, ::step][::-1])     # 0행이 위 (GLIM은 v를 뒤집어 읽는다)
                fn = f'alpha_{len(alpha_tex)}.r8'
                (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8).tofile(os.path.join(A.out, fn))
                idx = len(alpha_tex)
                alpha_tex.append(dict(file=fn, w=int(a.shape[1]), h=int(a.shape[0]), image=img.name if ch == 'a' else f'{img.name}:{ch}',
                                      mean=round(float(a.mean()), 4)))
        elif w == 0 or h == 0:
            stats.setdefault('alpha_missing_images', []).append(img.name)
    except Exception as ex:      # 파일 없음 등
        stats.setdefault('alpha_missing_images', []).append(f'{img.name}: {ex}')
    alpha_tex_idx[key] = idx
    return idx


SHEET_TILES = {}            # 타일 -> 불투명도 시트의 alphas 번호 (-1: 시트 없음)


def sheet_alpha(tile):
    """불투명도 시트(--alpha-sheet) 한 장을 알파 그림으로. 뒷면 시트(타일 +30)는 앞면 타일의 시트를 쓴다"""
    tile = tile - 10 * B_ROWS if tile >= 1001 + 10 * B_ROWS else tile
    if tile in SHEET_TILES:
        return SHEET_TILES[tile]
    idx = -1
    path = A.alpha_sheet.replace('{tile}', str(tile)) if A.alpha_sheet else ''
    if path and os.path.exists(path):
        img = bpy.data.images.load(path, check_existing=False)
        img.colorspace_settings.name = 'Non-Color'          # 불투명도 값 그대로 (combined_setup.py가 Non-Color로 저장)
        w, h = img.size
        px = np.empty(w * h * img.channels, np.float32)
        img.pixels.foreach_get(px)
        a = px.reshape(h, w, img.channels)[..., 0]
        bpy.data.images.remove(img)
        step = max(1, math.ceil(max(w, h) / ALPHA_MAX))
        a = np.ascontiguousarray(a[::step, ::step][::-1])
        fn = f'alpha_{len(alpha_tex)}.r8'
        (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8).tofile(os.path.join(A.out, fn))
        idx = len(alpha_tex)
        alpha_tex.append(dict(file=fn, w=int(a.shape[1]), h=int(a.shape[0]), image=os.path.basename(path), mean=round(float(a.mean()), 4)))
    SHEET_TILES[tile] = idx
    return idx


def tex_uv_source(node):
    """이미지 노드 Vector 입력 → (UV 이름('' = 활성 렌더 UV), 4x4 변환 또는 None). 모르는 연결이면 None"""
    v = node.inputs['Vector']
    if not v.links:
        return '', None
    f = v.links[0].from_node
    xf = None
    if f.type == 'MAPPING':
        from mathutils import Euler, Matrix, Vector
        loc = Vector(f.inputs['Location'].default_value)
        rot = Euler(f.inputs['Rotation'].default_value).to_matrix().to_4x4()
        sc = Vector(f.inputs['Scale'].default_value)
        S = Matrix.Diagonal((*sc, 1.0))
        if f.vector_type == 'POINT':
            xf = Matrix.Translation(loc) @ rot @ S
        elif f.vector_type == 'TEXTURE':
            xf = (Matrix.Translation(loc) @ rot @ S).inverted_safe()
        else:
            return None
        xf = np.array(xf, dtype=np.float64)
        if not f.inputs['Vector'].links:
            return '', xf
        f = f.inputs['Vector'].links[0].from_node
    if f.type == 'UVMAP':
        return f.uv_map, xf
    if f.type == 'TEX_COORD' and v.links[0].from_socket.name in ('UV', 'Vector'):
        return '', xf
    return None


def _alpha_source(sock):
    """sock에 물린 (이미지 노드, 채널) — furn_web.source_image 와 같은 길: Reroute, 색 Mix의 A 입력, Separate Color.
    모르는 연결이면 None"""
    link = sock.links[0]
    node, out = link.from_node, link.from_socket.name
    hops = 0
    while hops < 8:
        hops += 1
        if node.type == 'REROUTE' and node.inputs[0].is_linked:
            link = node.inputs[0].links[0]
        elif node.type in ('MIX', 'MIX_RGB'):
            a = next((x for x in node.inputs if x.enabled and x.identifier in ('A_Color', 'Color1') and x.is_linked), None)
            if a is None:
                return None
            link = a.links[0]
        elif node.type in ('SEPARATE_COLOR', 'SEPRGB', 'SEPARATE_RGB') and node.inputs[0].is_linked:
            ch = {'Red': 'r', 'R': 'r', 'Green': 'g', 'G': 'g', 'Blue': 'b', 'B': 'b'}.get(out)
            if ch is None:
                return None
            link = node.inputs[0].links[0]
            node = link.from_node
            return (node, ch) if node.type == 'TEX_IMAGE' else None
        else:
            break
        node, out = link.from_node, link.from_socket.name
    if node.type != 'TEX_IMAGE' or node.image is None:
        return None
    return node, ('a' if out == 'Alpha' else 'y')


def _vertex_alpha_is_one(mat, node, out_name):
    """furn_web.vertex_alpha_is_one: 이 재질을 쓰는 면에서 색 속성이 모두 1이면 곱해도 그대로"""
    attr = getattr(node, 'attribute_name', None) if node.type == 'ATTRIBUTE' else getattr(node, 'layer_name', None)
    for o in bpy.data.objects:
        if o.type != 'MESH' or mat.name not in o.data.materials:
            continue
        me = o.data
        ca = me.color_attributes.get(attr) if attr else me.color_attributes.active_color
        if ca is None or ca.domain not in ('CORNER', 'POINT'):
            return False
        slots = [i for i, x in enumerate(me.materials) if x is not None and x.name == mat.name]
        mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi)
        faces = np.isin(mi, slots)
        if not faces.any():
            continue
        px = np.empty(len(ca.data) * 4, np.float32); ca.data.foreach_get('color', px); px = px.reshape(-1, 4)
        st = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_start', st)
        tt = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get('loop_total', tt)
        idx = np.concatenate([np.arange(a, a + b) for a, b in zip(st[faces], tt[faces])])
        if ca.domain == 'POINT':
            lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', lv)
            idx = np.unique(lv[idx])
        sel = px[idx][:, 3] if out_name == 'Alpha' else px[idx][:, :3]
        if sel.size and sel.min() < .999:
            return False
    return True


def _alpha_product(sock, mat, depth=0):
    """(이미지 노드와 채널 또는 None, 상수) — 알파 = 텍스처 하나 x 상수들 x 1인 색 속성 (furn_web.alpha_product). 모르면 None"""
    if not sock.is_linked:
        return None, float(sock.default_value)
    if depth > 6:
        return None
    src = _alpha_source(sock)
    if src is not None:
        return src, 1.0
    node, out = sock.links[0].from_node, sock.links[0].from_socket.name
    if node.type in ('ATTRIBUTE', 'VERTEX_COLOR'):
        return (None, 1.0) if _vertex_alpha_is_one(mat, node, out) else None
    if node.type == 'MATH' and node.operation == 'MULTIPLY':
        tex, k = None, 1.0
        for i in node.inputs[:2]:
            r = _alpha_product(i, mat, depth + 1)
            if r is None or (r[0] is not None and tex is not None):
                return None
            tex = tex or r[0]
            k *= r[1]
        return tex, k
    return None


def malpha(m):
    """재질 알파: None(불투명) 또는 dict(intensity, tex, uv, xf, wrap, sheet).
    알파 = 재질 원래의 알파 맵·값(웹 뷰어가 읽는 것과 같은 길, furn_web.alpha_product). 그 길로 못 읽는 재질(웹은 이때
    불투명도 시트를 굽는다)은 sheet=True: 그 시트를 라이트맵 UV로 읽는다(--alpha-sheet, 없으면 불투명)."""
    if m is None or not m.use_nodes or m.node_tree is None:
        return None
    if m.name in mat_alpha:
        return mat_alpha[m.name]
    res = None
    n = surface_node(m)
    if n is None or not is_bsdf(n):
        n = next((x for x in m.node_tree.nodes if is_bsdf(x)), None)
    if n is not None:
        material_flags(m, n)
        al = n.inputs.get('Alpha')
        r = _alpha_product(al, m) if al is not None else (None, 1.0)
        if r is None:
            res = dict(intensity=1.0, tex=-1, uv='', xf=None, wrap=False, sheet=True)
            stats.setdefault('alpha_from_sheet', []).append(m.name)
        else:
            (src, k) = r
            if src is None:
                if k < 0.999:
                    res = dict(intensity=k, tex=-1, uv='', xf=None, wrap=True, sheet=False)
            else:
                node, ch = src
                ti = image_alpha(node.image, ch)
                uvs = tex_uv_source(node)
                if ti >= 0 and uvs is not None:
                    res = dict(intensity=k, tex=ti, uv=uvs[0], xf=uvs[1], wrap=node.extension == 'REPEAT', sheet=False)
                elif ti >= 0:
                    res = dict(intensity=1.0, tex=-1, uv='', xf=None, wrap=False, sheet=True)
                    stats.setdefault('alpha_from_sheet', []).append(f'{m.name}: UV 연결')
                elif k < 0.999:
                    res = dict(intensity=k, tex=-1, uv='', xf=None, wrap=True, sheet=False)
    mat_alpha[m.name] = res
    if res is not None:
        stats['alpha_materials'].append(m.name)
    return res


# ---- 재질 발광 -----------------------------------------------------------------
# 운영 BAKE_WHITE는 Emission Color·Strength를 원래 재질에서 그대로 받고 emit 패스까지 굽는다(white_materials.py).
# 그래서 발광 텍셀은 자기 방출이 라이트맵에 더해지고, 둘레도 그 빛을 받는다.
# 여기서는 방출(색 × 세기, 선형)을 라이트맵 UV 공간 그림(그룹 emission)으로 그리고 메시를 emissive로 표시한다.
mat_emit = {}               # 재질 이름 -> None 또는 dict(rgb, tex, uv, xf, wrap)
emit_img = {}               # 이미지 이름 -> (h, w, 3) 선형 RGB(0행이 아래) 또는 None


def emission_image(img):
    if img.name not in emit_img:
        arr = None
        try:
            w, h = img.size
            if w > 0 and h > 0:
                px = np.empty(w * h * 4, np.float32)
                img.pixels.foreach_get(px)
                arr = px.reshape(h, w, 4)[..., :3].copy()
                if not img.is_float and img.colorspace_settings.name == 'sRGB':      # 8비트 sRGB는 Cycles처럼 선형으로
                    arr = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4).astype(np.float32)
        except Exception as ex:      # 파일 없음 등
            stats.setdefault('emission_unsupported', []).append(f'{img.name}: {ex}')
        emit_img[img.name] = arr
    return emit_img[img.name]


def memission(m):
    """재질 발광: None 또는 dict(rgb=RGB 배율, tex=이미지 이름 또는 None, uv, xf, wrap). 방출 = 색 × 세기"""
    if m is None or not m.use_nodes or m.node_tree is None:
        return None
    if m.name in mat_emit:
        return mat_emit[m.name]
    res = None
    n = surface_node(m)
    if n is None or not is_bsdf(n):
        n = next((x for x in m.node_tree.nodes if is_bsdf(x)), None)
    es = n.inputs.get('Emission Strength') if n is not None else None
    ec = n.inputs.get('Emission Color') if n is not None else None
    if es is not None and ec is not None:
        if es.is_linked:
            stats.setdefault('emission_unsupported', []).append(f'{m.name}: 세기 연결')
        elif es.default_value > 0:
            s = float(es.default_value)
            if not ec.is_linked:
                c = np.array(ec.default_value[:3], np.float64) * s
                if c.max() > 0:
                    res = dict(rgb=c, tex=None, uv='', xf=None, wrap=True)
            else:
                f, sock = ec.links[0].from_node, ec.links[0].from_socket
                ok = f.type == 'TEX_IMAGE' and f.image is not None and sock.name == 'Color'
                src = tex_uv_source(f) if ok else None
                if src is not None and emission_image(f.image) is not None:
                    res = dict(rgb=np.full(3, s), tex=f.image.name, uv=src[0], xf=src[1], wrap=f.extension == 'REPEAT')
                else:
                    stats.setdefault('emission_unsupported', []).append(f'{m.name}: {f.type}')
    mat_emit[m.name] = res
    if res is not None:
        stats.setdefault('emission_materials', []).append(m.name)
    return res


def raster_emission(out, luv, tri, uvt, em):
    """발광 삼각형을 라이트맵 텍셀(0행이 위)에 그린다. 텍셀 중심이 삼각형 안이면 칠하고,
    0.71텍셀(텍셀 반대각선) 안쪽 바깥 텍셀은 비어 있을 때만 칠한다(GLIM 커버리지 가장자리 텍셀용)."""
    res = out.shape[0]
    P = np.stack([luv[:, 0] * res, (1.0 - luv[:, 1]) * res], -1)
    tex = emit_img[em['tex']] if em['tex'] else None
    for t in tri:
        a, b, c = P[t]
        lo, hi = np.floor(np.minimum(np.minimum(a, b), c) - 1).astype(int), np.ceil(np.maximum(np.maximum(a, b), c) + 1).astype(int)
        x0, y0, x1, y1 = max(lo[0], 0), max(lo[1], 0), min(hi[0], res), min(hi[1], res)
        v0, v1 = b - a, c - a
        den = v0[0] * v1[1] - v0[1] * v1[0]
        if x1 <= x0 or y1 <= y0 or abs(den) < 1e-12:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1]
        d = np.stack([xs.ravel() + 0.5 - a[0], ys.ravel() + 0.5 - a[1]], -1)
        l1 = (d[:, 0] * v1[1] - d[:, 1] * v1[0]) / den
        l2 = (v0[0] * d[:, 1] - v0[1] * d[:, 0]) / den
        L = np.stack([1 - l1 - l2, l1, l2], -1)
        dist = L * abs(den) / np.array([np.linalg.norm(c - b), np.linalg.norm(v1), np.linalg.norm(v0)])  # 각 변까지 거리(px)
        near = (dist >= -0.71).all(1)
        if not near.any():
            continue
        inside = (dist >= 0).all(1)
        Lc = np.clip(L[near], 0, None)
        Lc /= Lc.sum(1, keepdims=True)
        if tex is None:
            col = np.broadcast_to(em['rgb'], (len(Lc), 3))
        else:
            uv = Lc @ uvt[t]
            h, w = tex.shape[:2]
            tx, ty = uv[:, 0] * w, uv[:, 1] * h
            if em['wrap']:
                tx, ty = np.mod(np.floor(tx), w), np.mod(np.floor(ty), h)
            tx = np.clip(tx, 0, w - 1).astype(int)
            ty = np.clip(ty, 0, h - 1).astype(int)
            col = tex[ty, tx] * em['rgb']
        yy, xx = ys.ravel()[near], xs.ravel()[near]
        put = inside[near] | (out[yy, xx].max(1) <= 0)
        out[yy[put], xx[put]] = col[put]


def loop_uv(me, name, xf):
    """루프별 UV0 (재질 알파 텍스처용)"""
    lay = me.uv_layers.get(name) if name else None
    if lay is None:
        lay = next((l for l in me.uv_layers if l.active_render), None) or me.uv_layers.active
    nl = len(me.loops)
    if lay is None:
        return np.zeros((nl, 2), np.float32)
    a = np.empty(nl * 2, np.float32)
    lay.data.foreach_get('uv', a)
    a = a.reshape(-1, 2)
    if xf is not None:
        p = np.c_[a.astype(np.float64), np.zeros(nl), np.ones(nl)] @ xf.T
        a = p[:, :2].astype(np.float32)
    return a      # float32: 알파 재질마다 루프 수만큼 잡히므로 (큰 장면에서 수 GB) 배정밀도로 두지 않는다


tiles = {}          # (그룹 접두어, tile) -> list of (name, pos, nrm, uv, idx, flags, uv0)
emission = {}       # (그룹 접두어, tile) -> (res, res, 3) 방출 그림(0행이 위)
casters = []
stats['alpha_triangles'] = 0
log('시작')
for inst in dg.object_instances:
    ob = inst.object
    if ob.type not in ('MESH', 'CURVE', 'SURFACE', 'FONT', 'META'):
        continue
    src = ob.original
    if src.hide_render:
        continue
    try:
        me = ob.to_mesh()
    except RuntimeError:
        continue
    if me is None or len(me.polygons) == 0:
        ob.to_mesh_clear()
        continue
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    if nt == 0:
        stats['skipped_no_tris'] += 1
        ob.to_mesh_clear()
        continue
    # 삼각형별 알파 묶음: -1 불투명, 아니면 재질 슬롯 번호
    mal = [malpha(m) for m in me.materials] or [None]
    me_names = [m.name if m is not None else '' for m in me.materials] or ['']
    tmat = np.empty(nt, np.int32)
    me.loop_triangles.foreach_get('material_index', tmat)
    tmat = np.clip(tmat, 0, len(mal) - 1)
    akey = np.array([i if a is not None else -1 for i, a in enumerate(mal)])[tmat]
    mem = [memission(m) for m in me.materials] or [None]
    ekey = np.array([e is not None for e in mem])[tmat]
    nl = len(me.loops)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    lvi = np.empty(nl, np.int32)
    me.loops.foreach_get('vertex_index', lvi)
    pos = co.reshape(-1, 3)[lvi].astype(np.float64)
    nrm = np.empty(nl * 3, np.float32)
    me.corner_normals.foreach_get('vector', nrm)
    nrm = nrm.reshape(-1, 3).astype(np.float64)
    tri = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get('loops', tri)
    tri = tri.reshape(-1, 3)
    uvl = me.uv_layers.get(A.uv)
    uv = None
    if uvl is not None:
        uv = np.empty(nl * 2, np.float32)
        uvl.data.foreach_get('uv', uv)
        uv = uv.reshape(-1, 2).astype(np.float64)
    # 재질별 루프 UV(알파 텍스처·방출 텍스처용)는 재질마다 루프 수만큼 잡히므로(370만 면에 재질 수백 개면 수십 GB) 미리 모두 만들지 않고
    # 필요할 때 읽어 몇 개만 들고 있는다. 시트 뒷면 복사본의 루프는 원본 루프(flip_loops)와 같은 UV다.
    uv_cache, flip_loops = {}, None

    def mat_uv(kind, k, spec):
        key = (kind, k)
        if key not in uv_cache:
            if len(uv_cache) >= 6:
                uv_cache.pop(next(iter(uv_cache)))
            a = loop_uv(me, spec['uv'], spec['xf'])
            if flip_loops is not None:
                a = np.concatenate([a, a[flip_loops]])
            uv_cache[key] = a
        return uv_cache[key]

    sheet_sel = None
    if A.sheet_flip and uv is not None and 'lm_sheet' in me.attributes:
        # 열린 시트(커튼·블라인드)의 면: 운영 굽기는 뒤집은 복사본을 FLIP_GAP 뒤에 두고 UV를 B_ROWS행 올려 굽는다
        sh = np.empty(len(me.polygons), bool)
        me.attributes['lm_sheet'].data.foreach_get('value', sh)
        tpoly = np.empty(nt, np.int32)
        me.loop_triangles.foreach_get('polygon_index', tpoly)
        sheet_sel = sh[tpoly]
    if sheet_sel is not None and sheet_sel.any():
        st = tri[sheet_sel]
        used_l = np.unique(st.ravel())
        remap = np.full(nl, -1, np.int64)
        remap[used_l] = np.arange(len(used_l)) + nl
        # 뒷면 위치: 같은 원본 정점을 쓰는 루프는 같은 곳으로 옮긴다(코너 노멀마다 옮기면 분할 노멀 모서리가 벌어진다).
        # 운영 Cycles 복사본이 정점 노멀로 한 번 옮기는 것과 같다
        nverts = len(me.vertices)
        vn = np.stack([np.bincount(lvi, nrm[:, i], minlength=nverts) for i in range(3)], 1)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        pos = np.concatenate([pos, pos[used_l] - vn[lvi[used_l]] * FLIP_GAP])
        nrm = np.concatenate([nrm, -nrm[used_l]])
        uv = np.concatenate([uv, uv[used_l] + (0.0, float(B_ROWS))])
        tri = np.concatenate([tri, remap[st][:, ::-1]]).astype(tri.dtype)
        tmat = np.concatenate([tmat, tmat[sheet_sel]])
        akey = np.concatenate([akey, akey[sheet_sel]])
        ekey = np.concatenate([ekey, ekey[sheet_sel]])
        flip_loops = used_l
        nt += int(sheet_sel.sum())
        nl += len(used_l)
        stats['sheet_flip_triangles'] = stats.get('sheet_flip_triangles', 0) + int(sheet_sel.sum())

    mw = np.array(inst.matrix_world, dtype=np.float64)
    m3, t = mw[:3, :3], mw[:3, 3]
    pos = pos @ m3.T + t
    nrm = nrm @ np.linalg.inv(m3)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    if np.linalg.det(m3) < 0:
        tri = tri[:, ::-1]
    pos, nrm = (pos @ YUP.T).astype(np.float32), (nrm @ YUP.T).astype(np.float32)
    name = src.name if not inst.is_instance else f'{src.name}@{inst.parent.name if inst.parent else "inst"}'
    stats['alpha_triangles'] += int((akey >= 0).sum())

    def sub(sel_tri):
        used, inv = np.unique(sel_tri.ravel(), return_inverse=True)
        return used, inv.reshape(-1, 3).astype(np.uint32)

    def aflags(k, used, tl=None, luv=None):
        """알파 묶음 k의 메시 플래그와 UV0 (시트 알파면 그 타일의 시트와 라이트맵 UV)"""
        if k < 0:
            return {}, None
        a = mal[k]
        if a.get('sheet'):
            ti = sheet_alpha(int(tl)) if (tl is not None and group_tag(src.name) == 'F') else -1
            if ti < 0:
                miss = stats.setdefault('alpha_sheet_missing', [])
                if me_names[k] not in miss:
                    miss.append(me_names[k])
                return {}, None                        # 시트가 없으면 불투명 (예전과 같음)
            return dict(transparent=True, alpha_blend=True, alpha_intensity=1.0, alpha_index=ti, alpha_wrap=False), luv
        f = dict(transparent=True, alpha_blend=True, alpha_intensity=a['intensity'], alpha_index=a['tex'],
                 alpha_wrap=a['wrap'])
        return f, (mat_uv('a', k, a)[used].astype(np.float32) if a['tex'] >= 0 else None)

    if uv is None:
        for k in np.unique(akey):
            used, idx = sub(tri[akey == k])
            f, u0 = aflags(k, used)
            casters.append((name, pos[used], nrm[used], np.zeros((len(used), 2), np.float32), idx, f, u0))
        stats['casters_only'] += 1
        ob.to_mesh_clear()
        continue
    stats['objects'] += 1
    log(f'{src.name}: 삼각형 {nt} 루프 {nl}')
    c = uv[tri].mean(axis=1)
    tu, tv = np.floor(c[:, 0]).astype(int), np.floor(c[:, 1]).astype(int)
    tile = 1001 + tu + 10 * tv
    for tl in np.unique(tile):
        u0, v0 = (tl - 1001) % 10, (tl - 1001) // 10
        log(f'  타일 {tl}: 삼각형 {int((tile == tl).sum())}')
        key = (group_tag(src.name), int(tl))
        for k in np.unique(akey):
            for e in (False, True):
                m_ = (tile == tl) & (akey == k) & (ekey == e)
                if not m_.any():
                    continue
                used, idx = sub(tri[m_])
                luv = (uv[used] - (u0, v0)).astype(np.float32)
                f, uvz = aflags(k, used, tl, luv)
                if e:
                    f = dict(f, emissive=True, emission_multiplier=1.0)
                    gname = f'{key[0]}{key[1]}'
                    eres = group_res(gname, key[1])
                    eimg = emission.setdefault(key, np.zeros((eres, eres, 3), np.float32))
                    luv_all = uv - (u0, v0)
                    for s in np.unique(tmat[m_]):
                        raster_emission(eimg, luv_all, tri[m_ & (tmat == s)], mat_uv('e', s, mem[s]) if mem[s]['tex'] else None, mem[s])
                    stats['emissive_triangles'] = stats.get('emissive_triangles', 0) + int(m_.sum())
                    log(f'  타일 {tl} 방출 삼각형 {int(m_.sum())}')
                tiles.setdefault(key, []).append((name, pos[used], nrm[used], luv, idx, f, uvz))
    uv_cache.clear()
    ob.to_mesh_clear()

log('메시 읽기 끝')
# ---- 그룹 + meshes.bin --------------------------------------------------
groups, meshes = [], []
gopts = json.loads(A.group_opts)
with open(os.path.join(A.out, 'meshes.bin'), 'wb') as fb:
    def put(name, gi, pos, nrm, uv, idx, uv0=None, **flags):
        off = fb.tell()
        fb.write(pos.astype('<f4').tobytes())
        fb.write(nrm.astype('<f4').tobytes())
        fb.write(uv.astype('<f4').tobytes())
        if uv0 is not None:
            fb.write(uv0.astype('<f4').tobytes())
            flags['has_uv0'] = True
        fb.write(idx.astype('<u4').tobytes())
        meshes.append(dict(name=name, offset=off, vertices=len(pos), indices=idx.size, group=gi, **flags))

    for key in sorted(tiles):
        gi = len(groups)
        gname = f'{key[0]}{key[1]}'
        g = dict(name=gname, res=group_res(gname, key[1]), albedo_color=[int(round(A.albedo * A.white_gain))] * 3 + [255],
                 denoise=False, dilate=True, fix_seams=False)
        g.update(gopts)
        if key in emission:
            g['emission'] = f'emission_{gi}.f32'
            emission[key].astype('<f4').tofile(os.path.join(A.out, g['emission']))
        groups.append(g)
        for (name, pos, nrm, uv, idx, flags, uv0) in tiles[key]:
            put(name, gi, pos, nrm, uv, idx, uv0, **flags)
    if casters:
        gi = len(groups)
        groups.append(dict(name='casters', res=16, discard=True, dilate=False))
        for (name, pos, nrm, uv, idx, flags, uv0) in casters:
            put(name, gi, pos, nrm, uv, idx, uv0, fix_seams=False, **flags)

log('meshes.bin 쓰기 끝')
# ---- 조명 ----------------------------------------------------------------
LP_DEPTH = ('Transmission Depth', 'Ray Depth', 'Diffuse Depth', 'Glossy Depth', 'Transparent Depth')


def light_shader(L):
    """조명 노드 → dict(mult, rgb, bb(흑체 K 목록), smooth). 해석 못 하면 None(이름만 기록하고 노드 없이 굽는다).
    Cycles: 방출 = 조명 세기 × 노드 Emission(색×세기). Light Falloff Quadratic은 세기×d²/(smooth+d²).
    Mix Shader의 Fac이 Light Path 깊이 출력이면 직접광(깊이 0)에서 첫 셰이더를 쓴다."""
    r = dict(mult=1.0, rgb=[1.0, 1.0, 1.0], bb=[], smooth=0.0)
    if getattr(L, 'use_temperature', False):
        r['bb'].append(float(L.temperature))
    r['mult'] *= 2.0 ** float(getattr(L, 'exposure', 0.0))
    if not L.use_nodes or L.node_tree is None:
        return r
    out = next((n for n in L.node_tree.nodes if n.type == 'OUTPUT_LIGHT' and n.is_active_output), None)
    if out is None or not out.inputs['Surface'].links:
        return r
    n = out.inputs['Surface'].links[0].from_node
    if n.type == 'MIX_SHADER':
        fac = n.inputs[0]
        if fac.links and fac.links[0].from_node.type == 'LIGHT_PATH' and fac.links[0].from_socket.name in LP_DEPTH:
            pick = n.inputs[1]
        elif not fac.links and fac.default_value in (0.0, 1.0):
            pick = n.inputs[1 if fac.default_value == 0.0 else 2]
        else:
            return None
        if not pick.links:
            r['mult'] = 0.0
            return r
        n = pick.links[0].from_node
    if n.type != 'EMISSION':
        return None
    st, col = n.inputs['Strength'], n.inputs['Color']
    if st.links:
        f, sock = st.links[0].from_node, st.links[0].from_socket
        if (f.type == 'LIGHT_FALLOFF' and sock.name == 'Quadratic' and not f.inputs['Strength'].links
                and not f.inputs['Smooth'].links):
            r['mult'] *= float(f.inputs['Strength'].default_value)
            r['smooth'] = float(f.inputs['Smooth'].default_value)
        else:
            return None
    else:
        r['mult'] *= float(st.default_value)
    if col.links:
        f = col.links[0].from_node
        if f.type == 'BLACKBODY' and not f.inputs['Temperature'].links:
            r['bb'].append(float(f.inputs['Temperature'].default_value))
        else:
            return None
    else:
        r['rgb'] = [float(x) for x in col.default_value[:3]]
    return r


lights = []
for inst in dg.object_instances:
    ob = inst.object
    if ob.type != 'LIGHT' or ob.original.hide_render:
        continue
    L = ob.data
    if L.type == 'AREA' and L.cycles.is_portal:
        stats['portals_skipped'] += 1
        continue
    mw = np.array(inst.matrix_world, dtype=np.float64)
    m3 = mw[:3, :3]
    sx, sy = np.linalg.norm(m3[:, 0]), np.linalg.norm(m3[:, 1])
    d = m3 @ (0, 0, -1)
    up = m3 @ (0, 1, 0)
    col = np.array(L.color[:3], dtype=np.float64)
    ls = light_shader(L)
    if ls is None:
        stats.setdefault('light_nodes_unsupported', []).append(ob.original.name)
        ls = dict(mult=1.0, rgb=[1.0, 1.0, 1.0], bb=[], smooth=0.0)
    col = col * ls['mult'] * np.array(ls['rgb'])
    e = dict(position=yup(mw[:3, 3]), direction=yup(d / np.linalg.norm(d)), up=yup(up / np.linalg.norm(up)),
             cast_shadows=bool(getattr(L, 'use_shadow', True)), name=ob.original.name)
    if L.type == 'POINT':
        e.update(type='point', color=(col * L.energy * CAL['point']).tolist(), range=CAL['range'],
                 shadow_radius_or_angle=L.shadow_soft_size * sx)
    elif L.type == 'SPOT':
        e.update(type='spot', color=(col * L.energy * CAL['spot']).tolist(), range=CAL['range'],
                 shadow_radius_or_angle=L.shadow_soft_size * sx, spot_outer=math.degrees(L.spot_size),
                 spot_inner_percent=(1.0 - L.spot_blend) * 100.0)
    elif L.type == 'SUN':
        # GLIM 방향광 각도 = 원반 반각(라디안), Blender angle = 지름 각도
        e.update(type='directional', color=(col * L.energy * CAL['sun']).tolist(),
                 shadow_radius_or_angle=0.5 * L.angle)
    elif L.type == 'AREA':
        w = L.size * sx
        h = (L.size_y if L.shape in ('RECTANGLE', 'ELLIPSE') else L.size) * sy
        if L.shape in ('DISK', 'ELLIPSE'):
            r = 0.5 * math.sqrt(w * h)
            area = math.pi * r * r
            e.update(type='disc', size=[r, r])
        else:
            area = w * h
            e.update(type='area', size=[w, h])
        if not getattr(L, 'normalize', True):
            area = 1.0              # normalize 끔: 세기를 면적으로 나누지 않음 (추정, 아직 Cycles와 맞춰 보지 않음)
        e.update(color=(col * L.energy / area * CAL['area']).tolist(), range=CAL['range'])
        if ls['smooth'] > 0:
            e['smooth'] = ls['smooth']
    else:
        continue
    if ls['smooth'] > 0 and e['type'] not in ('area', 'disc'):
        stats.setdefault('light_smooth_ignored', []).append(ob.original.name)
    if ls['bb']:
        e['_bb'] = ls['bb']          # 흑체 색은 하늘 렌더 함수가 생긴 뒤 곱한다
    if ls['mult'] != 1.0 or ls['smooth'] > 0 or ls['bb']:
        stats.setdefault('light_nodes', {})[ob.original.name.split('.')[0]] = dict(
            mult=ls['mult'], smooth=ls['smooth'], blackbody=ls['bb'])
    stats['lights'][e['type']] = stats['lights'].get(e['type'], 0) + 1
    lights.append(e)

# ---- 하늘 ----------------------------------------------------------------


def cube_dirs(n):
    """Vulkan 큐브맵 면 순서(+X -X +Y -Y +Z -Z)의 텍셀 방향 (GLIM Y-up 좌표)"""
    s = (np.arange(n) + 0.5) / n * 2 - 1
    sc, tc = np.meshgrid(s, s)          # sc: 가로(오른쪽), tc: 세로(아래)
    one = np.ones_like(sc)
    faces = [(one, -tc, -sc), (-one, -tc, sc), (sc, one, tc), (sc, -one, -tc), (sc, -tc, one), (-sc, -tc, -one)]
    d = np.stack([np.stack(f, -1) for f in faces])
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def gpu_prefs():
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for dev in ('OPTIX', 'CUDA'):
        prefs.compute_device_type = dev
        prefs.refresh_devices()
        on = [d for d in prefs.devices if d.type == dev]
        for d in prefs.devices:
            d.use = d.type == dev
        if on:
            return True
    return False


def pano_render(world, width, samples, tag):
    """world를 정거원통 파노라마로 찍어 (H, W, 3) 선형 값을 돌려준다(위가 0행)"""
    s = bpy.data.scenes.get('EBV_PANO') or bpy.data.scenes.new('EBV_PANO')
    s.world = world
    s.render.engine = 'CYCLES'
    s.cycles.device = 'GPU' if gpu_prefs() else 'CPU'
    s.cycles.samples = samples
    s.cycles.use_denoising = False
    s.cycles.use_adaptive_sampling = False
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = width, width // 2, 100
    s.render.film_transparent = False
    s.view_settings.view_transform = 'Standard'
    s.view_settings.look = 'None'
    s.view_settings.exposure = 0.0
    s.view_settings.gamma = 1.0
    s.render.image_settings.file_format = 'OPEN_EXR'
    s.render.image_settings.color_depth = '32'
    if s.camera is None:
        cd = bpy.data.cameras.new('EBV_PANO_CAM')
        cd.type = 'PANO'
        cd.panorama_type = 'EQUIRECTANGULAR'
        cam = bpy.data.objects.new('EBV_PANO_CAM', cd)
        s.collection.objects.link(cam)
        cam.rotation_euler = (math.pi / 2, 0, 0)
        s.camera = cam
    path = os.path.join(A.out, f'_pano_{tag}.exr')
    s.render.filepath = path
    bpy.ops.render.render(write_still=True, scene=s.name)
    img = bpy.data.images.load(path, check_existing=False)
    W, H = img.size
    px = np.empty(W * H * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    os.remove(path)
    return px.reshape(H, W, 4)[::-1, :, :3].astype(np.float64)


def lightpath_to_diffuse(tree, undo):
    """Light Path의 Is Camera Ray·Is Glossy Ray 출력을 0으로 바꾼다(그룹 안까지). 확산광이 보는 하늘"""
    for n in list(tree.nodes):
        if n.type == 'GROUP' and n.node_tree is not None:
            lightpath_to_diffuse(n.node_tree, undo)
        if n.type != 'LIGHT_PATH':
            continue
        for name in ('Is Camera Ray', 'Is Glossy Ray', 'Is Singular Ray', 'Is Reflection Ray'):
            so = n.outputs.get(name)
            if so is None or not so.is_linked:
                continue
            zero = tree.nodes.new('ShaderNodeValue')
            zero.outputs[0].default_value = 0.0
            for l in list(so.links):
                to = l.to_socket
                tree.links.remove(l)
                tree.links.new(zero.outputs[0], to)
                undo.append(name)


def find_node(tree, name, seen=None):
    seen = seen if seen is not None else set()
    for n in tree.nodes:
        if n.name == name:
            return n
        if n.type == 'GROUP' and n.node_tree is not None and n.node_tree.name not in seen:
            seen.add(n.node_tree.name)
            r = find_node(n.node_tree, name, seen)
            if r is not None:
                return r
    return None


def world_from_pano(world, width):
    """절차적 하늘 → (큐브맵, 태양 방향광 또는 None, 설명). 방향은 Generated 좌표 파노라마로 픽셀마다 잰다."""
    # 1) 픽셀별 방향 (Blender 좌표)
    dw = bpy.data.worlds.new('EBV_DIR')
    dw.use_nodes = True
    nt = dw.node_tree
    tc = nt.nodes.new('ShaderNodeTexCoord')
    bg = nt.nodes['Background']
    bg.inputs['Strength'].default_value = 1.0
    nt.links.new(tc.outputs['Generated'], bg.inputs['Color'])
    dirs = pano_render(dw, width, 1, 'dir')
    ln = np.linalg.norm(dirs, axis=-1)
    assert abs(np.median(ln) - 1.0) < 0.01 and dirs[..., 2].min() < -0.99 and dirs[..., 2].max() > 0.99, \
        f'Generated가 방향이 아님: |d| 중앙값 {np.median(ln):.3f}'
    dirs /= ln[..., None]
    # 2) 확산광이 보는 하늘 (태양 켬 / 끔)
    undo = []
    lightpath_to_diffuse(world.node_tree, undo)
    with_sun = pano_render(world, width, 16, 'sun')
    sun_node = find_node(world.node_tree, A.sun_node)
    sun = None
    note = f'pano {width}x{width // 2}, Light Path 출력 {len(undo)}개 0으로'
    if sun_node is not None:
        s_in = sun_node.inputs['Strength']
        for l in list(s_in.links):
            sun_node.id_data.links.remove(l)
        s_in.default_value = 0.0
        sky_px = pano_render(world, width, 16, 'nosun')
        diff = np.clip(with_sun - sky_px, 0, None)
        H, W = diff.shape[:2]
        d_omega = (2 * np.pi / W) * (np.pi / H) * np.abs(np.cos(np.arcsin(np.clip(dirs[..., 2], -1, 1))))
        lum = diff @ np.array([0.2126, 0.7152, 0.0722])
        if lum.max() > 0:
            # 태양 노드는 원반만이 아니라 하늘 전체를 밝힌다(eb-uv25: 차이의 32%가 원반 밖).
            # 원반(core)만 방향광으로 떼고, 원반 밖은 태양 켠 하늘 그대로 큐브맵에 남긴다.
            # 전부 방향광으로 옮기면 태양을 등진 면이 약 15% 어두워진다(docs/results.md ⑤).
            core = lum > 0.05 * lum.max()
            E = (diff[core] * d_omega[core][:, None]).sum(0)       # 태양에 수직인 면의 조도 (채널별)
            E_all = (diff * d_omega[..., None]).reshape(-1, 3).sum(0)
            wgt = np.where(core, lum * d_omega, 0.0).ravel()
            dsun = (dirs.reshape(-1, 3) * wgt[:, None]).sum(0)
            dsun /= np.linalg.norm(dsun)
            omega = d_omega[core].sum()
            half_angle = math.sqrt(omega / math.pi)
            sky_px = np.where(core[..., None], sky_px, with_sun)
            sun = dict(type='directional', name='world_sun', position=[0, 0, 0],
                       direction=yup(-dsun), up=yup((0, 0, 1) if abs(dsun[2]) < 0.9 else (0, 1, 0)),
                       color=(E * CAL['sun'] * A.world_gain * A.white_gain).tolist(), shadow_radius_or_angle=half_angle, cast_shadows=True)
            note += (f', 태양 분리(원반만): 방향 {np.round(dsun, 3).tolist()}, 조도 {np.round(E, 3).tolist()}'
                     f' (태양 노드 전체의 {float(E @ [0.2126, 0.7152, 0.0722] / max(E_all @ [0.2126, 0.7152, 0.0722], 1e-9)) * 100:.0f}%),'
                     f' 반각 {math.degrees(half_angle):.2f}°')
    else:
        sky_px = with_sun
        note += ', 태양 노드 없음'
    # 3) 큐브맵: 큐브 텍셀 방향 → 파노라마 픽셀(측정한 방향표에서 가장 가까운 경도·위도)
    H, W = sky_px.shape[:2]
    lon = np.arctan2(dirs[..., 1], dirs[..., 0])
    latv = np.arcsin(np.clip(dirs[..., 2], -1, 1))
    # 행마다 위도는 같고 열마다 경도가 일정하게 변한다고 보고 선형 맞춤
    row_lat = latv.mean(axis=1)
    col_lon = np.unwrap(lon[H // 2])
    a_lon, b_lon = np.polyfit(np.arange(W) + 0.5, col_lon, 1)
    a_lat, b_lat = np.polyfit(np.arange(H) + 0.5, row_lat, 1)
    d = cube_dirs(A.sky_size) @ YUP
    lo = np.arctan2(d[..., 1], d[..., 0])
    la = np.arcsin(np.clip(d[..., 2], -1, 1))
    xi = np.mod(np.round((lo - b_lon) / a_lon - 0.5), W).astype(int)
    # 경도 맞춤이 2π 주기라 위 식이 틀리면 반대 부호 경우도 있다 → 측정 방향과 비교해 확인
    yi = np.clip(np.round((la - b_lat) / a_lat - 0.5), 0, H - 1).astype(int)
    err = np.degrees(np.arccos(np.clip((dirs[yi, xi] * d).sum(-1), -1, 1)))
    note += f', 큐브맵 방향 오차 중앙 {np.median(err):.2f}° 최대 {err.max():.2f}°'
    cube = np.concatenate([sky_px[yi, xi] * A.world_gain * A.white_gain * CAL['world'], np.ones(xi.shape + (1,))], -1)
    # 에너지 확인: 축 방향 6개 면이 받는 조도를 파노라마(태양 켬)와 큐브맵+태양 방향광으로 각각 계산해 비교
    Y = np.array([0.2126, 0.7152, 0.0722])
    d_om = (2 * np.pi / W) * (np.pi / H) * np.abs(np.cos(np.arcsin(np.clip(dirs[..., 2], -1, 1))))
    n = A.sky_size
    s_ = (np.arange(n) + 0.5) / n * 2 - 1
    sc_, tc_ = np.meshgrid(s_, s_)
    c_om = (2 / n) ** 2 / (1 + sc_ ** 2 + tc_ ** 2) ** 1.5
    cube_l = (cube[..., :3] / (A.world_gain * A.white_gain * CAL['world'])) @ Y
    pano_l = with_sun @ Y
    sun_l = float(E @ Y) if sun is not None else 0.0
    checks = []
    for nv in np.eye(3).tolist() + (-np.eye(3)).tolist():
        nv = np.array(nv)
        e_p = float((pano_l * np.clip(dirs @ nv, 0, None) * d_om).sum())
        e_c = float((cube_l * np.clip(d @ nv, 0, None) * c_om).sum()) + (sun_l * max(0.0, float(dsun @ nv)) if sun is not None else 0.0)
        checks.append(round(e_c / max(e_p, 1e-9), 4))
    stats['sky_check'] = dict(normals='+X +Y +Z -X -Y -Z (Blender)', cube_over_pano=checks)
    note += f', 큐브맵+태양/파노라마 조도 비(축 6개) {checks}'
    bpy.data.worlds.remove(dw)
    return cube.astype('<f4'), sun, note


sky = {'color': [0.0, 0.0, 0.0]}
w = scene.world
sky_note = 'none'
if A.world_pano > 0 and w is not None and w.use_nodes:
    cube, sun_light, sky_note = world_from_pano(w, A.world_pano)
    cube.tofile(os.path.join(A.out, 'sky.f32'))
    sky = {'cubemap': 'sky.f32', 'size': A.sky_size}
    if sun_light is not None:
        lights.append(sun_light)
        stats['lights']['world_sun'] = 1
elif w is not None and w.use_nodes:
    out = next((n for n in w.node_tree.nodes if n.type == 'OUTPUT_WORLD' and n.is_active_output), None)
    bg = out.inputs['Surface'].links[0].from_node if out and out.inputs['Surface'].is_linked else None
    if bg is not None and bg.type == 'BACKGROUND':
        strength = bg.inputs['Strength'].default_value * A.world_gain * A.white_gain * CAL['world']
        cin = bg.inputs['Color']
        env = cin.links[0].from_node if cin.is_linked else None
        if env is not None and env.type == 'TEX_ENVIRONMENT' and env.image is not None:
            img = env.image
            W, H = img.size
            px = np.empty(W * H * 4, np.float32)
            img.pixels.foreach_get(px)
            px = px.reshape(H, W, 4)
            d = cube_dirs(A.sky_size) @ YUP   # GLIM Y-up -> Blender Z-up 방향
            u = -np.arctan2(d[..., 1], d[..., 0]) / (2 * np.pi) + 0.5
            v = np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1])) / np.pi + 0.5
            xi = np.clip((u * W).astype(int), 0, W - 1)
            yi = np.clip((v * H).astype(int), 0, H - 1)
            cube = px[yi, xi].copy()
            cube[..., :3] *= strength
            cube[..., 3] = 1.0
            cube.astype('<f4').tofile(os.path.join(A.out, 'sky.f32'))
            sky = {'cubemap': 'sky.f32', 'size': A.sky_size}
            sky_note = f'environment {img.name} {W}x{H} x{strength:.3f} (매핑 노드 회전은 무시)'
        else:
            c = cin.default_value
            sky = {'color': [c[0] * strength, c[1] * strength, c[2] * strength], 'size': 8}
            sky_note = f'color x{strength:.3f}'
    else:
        sky_note = 'unsupported world tree (검정으로 둠)'

# ---- 조명 흑체 색 (Blender Blackbody 노드 값을 Cycles로 직접 찍는다) -------------------
_bb_rgb = {}


def blackbody_rgb(T):
    if T not in _bb_rgb:
        w = bpy.data.worlds.new('EBV_BB')
        w.use_nodes = True
        nt = w.node_tree
        bb = nt.nodes.new('ShaderNodeBlackbody')
        bb.inputs['Temperature'].default_value = T
        bg = next(n for n in nt.nodes if n.type == 'BACKGROUND')
        bg.inputs['Strength'].default_value = 1.0
        nt.links.new(bb.outputs['Color'], bg.inputs['Color'])
        img = pano_render(w, 16, 1, 'bb')
        _bb_rgb[T] = img.reshape(-1, 3).mean(0)
        stats.setdefault('blackbody', {})[str(T)] = [round(float(x), 5) for x in _bb_rgb[T]]
    return _bb_rgb[T]


for e in lights:
    for T in e.pop('_bb', []):
        e['color'] = (np.array(e['color']) * blackbody_rgb(T)).tolist()
    if e.get('name') != 'world_sun':   # 하늘 태양은 위에서 이미 곱함
        e['color'] = (np.array(e['color']) * A.white_gain).tolist()
stats['white_gain'] = A.white_gain

config = {}
config.update(json.loads(A.config))
doc = dict(version=1, source=bpy.data.filepath, uv=A.uv, config=config, sky=sky, groups=groups, bin='meshes.bin',
           meshes=meshes, lights=lights, alphas=[{k: a[k] for k in ('file', 'w', 'h')} for a in alpha_tex])
json.dump(doc, open(os.path.join(A.out, 'scene.json'), 'w'), indent=1)
stats.update(groups=len(groups), meshes=len(meshes), vertices=int(sum(m['vertices'] for m in meshes)),
             triangles=int(sum(m['indices'] for m in meshes) // 3), sky=sky_note, export_s=round(time.time() - T0, 2),
             calibration=CAL)
stats['emissive_materials'] = sorted(set(stats['emissive_materials']))
stats['alpha_materials'] = sorted(set(stats['alpha_materials']))
stats['alpha_textures'] = [{k: a[k] for k in ('image', 'w', 'h', 'mean')} for a in alpha_tex]
json.dump(stats, open(os.path.join(A.out, 'export_info.json'), 'w'), indent=1, ensure_ascii=False)
print('EXPORT', json.dumps({k: v for k, v in stats.items() if k not in ('emissive_materials', 'alpha_materials')},
                           ensure_ascii=False), flush=True)
