"""pipeline/glim_build.py: 메시 데이터 -> GLIM 입력(meshes.bin, emission_*.f32, alpha_*.r8 와 그룹·메시 목록). Blender 없이 numpy 만 쓴다.

glim_export.py 의 메시 처리 부분을 그대로 옮긴 것이다(좌표 변환, 타일 나누기, 양면 시트 복사, 알파·발광 묶음, meshes.bin 쓰기).
메시 데이터(인스턴스 하나의 배열 묶음 d)를 만드는 쪽만 다르다:
  - 기본 경로: glim_export.py 가 Blender 메시에서 바로 만들어 add_instance(d)에 넘긴다 (출력 바이트 동일).
  - 캐시 경로(EB_GLIM_EXPORT=cache): glim_export.py 가 d 를 mesh_cache 폴더에 쓰고, 이 파일을 별도 프로세스로 돌린다.
    Blender 는 그동안 하늘(Cycles)·조명을 처리한다.
      python3 pipeline/glim_build.py --cache DIR --out SCENE_DIR

d 의 항목: name, src_name, matrix(4x4), co(정점 xyz f32), lvi(루프→정점), nrm(루프 노멀 f32), tri(삼각형→루프 N×3), tmat(삼각형 재질 슬롯),
uv(루프 라이트맵 UV f32, 없으면 None), sheet_sel(삼각형별 양면 시트 여부 bool, 없으면 None), mal/mem(재질 슬롯별 알파·발광 사양 또는 None),
me_names, loop_uv(이름 -> 루프 UV f32 (nl,2), ''은 활성 UV)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glim_raster  # noqa: E402

B_ROWS = 3          # combined_setup.py B_ROWS: 뒷면 시트는 UV를 3행(UDIM +30) 위로 옮긴다
FLIP_GAP = 0.002    # combined_setup.py FLIP_GAP: 뒷면 복사본은 뒤쪽으로 이만큼 띄운다
ALPHA_MAX = 2048    # 알파 텍스처 최대 변 길이(넘으면 건너뛰며 줄인다)

# Blender Z-up -> GLIM Y-up
YUP = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)

DEFAULT_ARGS = dict(res=1024, res_map='', res_prefix='', sheet_flip=1, alpha_sheet='', group_tag='', albedo=255,
                    white_gain=1.0, group_opts='{}')


def sheet_loader_pil(path):
    """불투명도 시트 PNG 의 첫 채널을 (h, w) 0~1 실수로, 아래 행이 앞(Blender pixels 와 같은 순서)으로 돌려준다 (Blender 없이)"""
    from PIL import Image
    im = Image.open(path)
    a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., 0]
    top = 65535.0 if a.dtype == np.uint16 or im.mode.startswith('I;16') else 255.0
    return np.ascontiguousarray(a[::-1]).astype(np.float32) / np.float32(top)


class Builder:
    def __init__(self, a, out, log=print, emit_img=None, alpha_tex=None, sheet_loader=sheet_loader_pil, fast_raster=True):
        """a: dict (DEFAULT_ARGS 와 같은 키). emit_img: 이름 -> (h,w,3) 선형 RGB. alpha_tex: 지금까지 쓴 알파 목록(이어서 쓴다)"""
        a = dict(DEFAULT_ARGS, **a)
        self.a = a
        self.out = out
        self.log = log
        self.emit_img = emit_img if emit_img is not None else {}
        self.alpha_tex = alpha_tex if alpha_tex is not None else []
        self.sheet_loader = sheet_loader
        self.fast_raster = fast_raster
        self.res_map = {k: int(v) for k, v in (kv.split(':') for kv in a['res_map'].split(',') if kv)}
        self.tags = [kv.split('=') for kv in a['group_tag'].split(',') if kv]
        self.res_prefix = {k: int(v) for k, v in (kv.split('=') for kv in a['res_prefix'].split(',') if kv)}
        self.tiles = {}          # (그룹 접두어, tile) -> list of (name, pos, nrm, uv, idx, flags, uv0)
        self.emission = {}       # (그룹 접두어, tile) -> (res, res, 3) 방출 그림(0행이 위)
        self.casters = []
        self.sheet_tiles = {}
        self.stats = {'objects': 0, 'casters_only': 0, 'alpha_triangles': 0}

    def group_res(self, gname, tile):
        """그룹 해상도: --res-map(이름 또는 타일) > --res-prefix(접두어) > --res"""
        return self.res_map.get(gname, self.res_map.get(str(tile), self.res_prefix.get(gname[:1], self.a['res'])))

    def group_tag(self, name):
        return next((t for k, t in self.tags if name.startswith(k)), '')

    def sheet_alpha(self, tile):
        """불투명도 시트 한 장을 알파 그림으로. 뒷면 시트(타일 +30)는 앞면 타일의 시트를 쓴다"""
        tile = tile - 10 * B_ROWS if tile >= 1001 + 10 * B_ROWS else tile
        if tile in self.sheet_tiles:
            return self.sheet_tiles[tile]
        idx = -1
        path = self.a['alpha_sheet'].replace('{tile}', str(tile)) if self.a['alpha_sheet'] else ''
        if path and os.path.exists(path):
            a = self.sheet_loader(path)
            h, w = a.shape
            step = max(1, math.ceil(max(w, h) / ALPHA_MAX))
            a = np.ascontiguousarray(a[::step, ::step][::-1])
            fn = f'alpha_{len(self.alpha_tex)}.r8'
            (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8).tofile(os.path.join(self.out, fn))
            idx = len(self.alpha_tex)
            self.alpha_tex.append(dict(file=fn, w=int(a.shape[1]), h=int(a.shape[0]), image=os.path.basename(path), mean=round(float(a.mean()), 4)))
        self.sheet_tiles[tile] = idx
        return idx

    def raster_emission(self, out, uv, off, tri, uvt, em):
        """발광 삼각형을 라이트맵 텍셀(0행이 위)에 그린다 (자세한 규칙은 glim_raster.py)"""
        tex = self.emit_img[em['tex']] if em['tex'] else None
        if self.fast_raster:
            glim_raster.raster_emission_fast(out, uv, off, tri, uvt, em, tex)
        else:
            glim_raster.raster_emission_ref(out, uv - off, tri, uvt, em, tex)

    def add_instance(self, d):
        stats, log = self.stats, self.log
        name, src_name = d['name'], d['src_name']
        mal, mem, me_names = d['mal'], d['mem'], d['me_names']
        tri, tmat, uv, nrm = d['tri'], d['tmat'], d['uv'], d['nrm']
        lvi = d['lvi']
        nt, nl = len(tri), len(nrm)
        tmat = np.clip(tmat, 0, len(mal) - 1)
        akey = np.array([i if a is not None else -1 for i, a in enumerate(mal)])[tmat]
        ekey = np.array([e is not None for e in mem])[tmat]
        pos = d['co'].reshape(-1, 3)[lvi].astype(np.float64)
        nrm = nrm.astype(np.float64)
        if uv is not None:
            uv = uv.astype(np.float64)
        # 재질별 루프 UV(알파 텍스처·방출 텍스처용)는 재질마다 루프 수만큼 잡히므로(370만 면에 재질 수백 개면 수십 GB) 미리 모두 만들지 않고
        # 필요할 때 읽어 몇 개만 들고 있는다. 시트 뒷면 복사본의 루프는 원본 루프(flip_loops)와 같은 UV다.
        uv_cache, flip_loops = {}, None

        def mat_uv(kind, k, spec):
            # 같은 UV 층·같은 변환을 쓰는 재질은 같은 배열을 쓴다 (알파·방출 구분 없이)
            key = (spec['uv'], None if spec['xf'] is None else spec['xf'].tobytes())
            if key not in uv_cache:
                if len(uv_cache) >= 6:
                    uv_cache.pop(next(iter(uv_cache)))
                a = d['loop_uv'](spec['uv'])
                if spec['xf'] is not None:
                    p = np.c_[a.astype(np.float64), np.zeros(len(a)), np.ones(len(a))] @ spec['xf'].T
                    a = p[:, :2].astype(np.float32)
                if flip_loops is not None:
                    a = np.concatenate([a, a[flip_loops]])
                uv_cache[key] = a
            return uv_cache[key]

        sheet_sel = d['sheet_sel']
        if sheet_sel is not None and sheet_sel.any():
            # 열린 시트(커튼·블라인드)의 면: 운영 굽기는 뒤집은 복사본을 FLIP_GAP 뒤에 두고 UV를 B_ROWS행 올려 굽는다
            st = tri[sheet_sel]
            used_l = np.unique(st.ravel())
            remap = np.full(nl, -1, np.int64)
            remap[used_l] = np.arange(len(used_l)) + nl
            # 뒷면 위치: 같은 원본 정점을 쓰는 루프는 같은 곳으로 옮긴다(코너 노멀마다 옮기면 분할 노멀 모서리가 벌어진다).
            # 운영 Cycles 복사본이 정점 노멀로 한 번 옮기는 것과 같다
            nverts = len(d['co']) // 3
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

        mw = np.asarray(d['matrix'], dtype=np.float64)
        m3, t = mw[:3, :3], mw[:3, 3]
        pos = pos @ m3.T + t
        nrm = nrm @ np.linalg.inv(m3)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        if np.linalg.det(m3) < 0:
            tri = tri[:, ::-1]
        pos, nrm = (pos @ YUP.T).astype(np.float32), (nrm @ YUP.T).astype(np.float32)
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
                ti = self.sheet_alpha(int(tl)) if (tl is not None and self.group_tag(src_name) == 'F') else -1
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
                self.casters.append((name, pos[used], nrm[used], np.zeros((len(used), 2), np.float32), idx, f, u0))
            stats['casters_only'] += 1
            return
        stats['objects'] += 1
        log(f'{src_name}: 삼각형 {nt} 루프 {nl}')
        c = uv[tri].mean(axis=1)
        tu, tv = np.floor(c[:, 0]).astype(int), np.floor(c[:, 1]).astype(int)
        tile = 1001 + tu + 10 * tv
        for tl in np.unique(tile):
            u0, v0 = (tl - 1001) % 10, (tl - 1001) // 10
            log(f'  타일 {tl}: 삼각형 {int((tile == tl).sum())}')
            key = (self.group_tag(src_name), int(tl))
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
                        eres = self.group_res(gname, key[1])
                        eimg = self.emission.setdefault(key, np.zeros((eres, eres, 3), np.float32))
                        for s in np.unique(tmat[m_]):
                            self.raster_emission(eimg, uv, (u0, v0), tri[m_ & (tmat == s)], mat_uv('e', s, mem[s]) if mem[s]['tex'] else None, mem[s])
                        stats['emissive_triangles'] = stats.get('emissive_triangles', 0) + int(m_.sum())
                        log(f'  타일 {tl} 방출 삼각형 {int(m_.sum())}')
                    self.tiles.setdefault(key, []).append((name, pos[used], nrm[used], luv, idx, f, uvz))

    def write(self):
        """그룹 + meshes.bin + emission_*.f32. (groups, meshes) 를 돌려준다"""
        a = self.a
        groups, meshes = [], []
        gopts = json.loads(a['group_opts'])
        with open(os.path.join(self.out, 'meshes.bin'), 'wb') as fb:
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

            for key in sorted(self.tiles):
                gi = len(groups)
                gname = f'{key[0]}{key[1]}'
                g = dict(name=gname, res=self.group_res(gname, key[1]),
                         albedo_color=[int(round(a['albedo'] * a['white_gain']))] * 3 + [255],
                         denoise=False, dilate=True, fix_seams=False)
                g.update(gopts)
                if key in self.emission:
                    g['emission'] = f'emission_{gi}.f32'
                    self.emission[key].astype('<f4').tofile(os.path.join(self.out, g['emission']))
                groups.append(g)
                for (name, pos, nrm, uv, idx, flags, uv0) in self.tiles[key]:
                    put(name, gi, pos, nrm, uv, idx, uv0, **flags)
            if self.casters:
                gi = len(groups)
                groups.append(dict(name='casters', res=16, discard=True, dilate=False))
                for (name, pos, nrm, uv, idx, flags, uv0) in self.casters:
                    put(name, gi, pos, nrm, uv, idx, uv0, fix_seams=False, **flags)
        return groups, meshes


# ---- 메시 캐시 (Blender 프로세스가 쓰고 이 파일이 읽는다) -------------------------------------------------

def _spec_to_json(s):
    if s is None:
        return None
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.items()}


def _spec_from_json(s):
    if s is None:
        return None
    s = dict(s)
    for k in ('xf', 'rgb'):
        if s.get(k) is not None:
            s[k] = np.array(s[k], dtype=np.float64)
    return s


ARRAYS = ('co', 'lvi', 'nrm', 'tri', 'tmat', 'uv', 'sheet_sel')


class CacheWriter:
    """add(d) 한 번이 인스턴스 하나. finish() 가 index.json 을 쓴다"""

    def __init__(self, path, args):
        os.makedirs(path, exist_ok=True)
        self.path, self.args, self.items = path, args, []

    def add(self, d):
        i = len(self.items)
        item = {k: d[k] for k in ('name', 'src_name', 'me_names')}
        item['matrix'] = np.asarray(d['matrix'], dtype=np.float64).tolist()
        item['mal'] = [_spec_to_json(s) for s in d['mal']]
        item['mem'] = [_spec_to_json(s) for s in d['mem']]
        item['has'] = [k for k in ARRAYS if d[k] is not None]
        for k in item['has']:
            np.save(os.path.join(self.path, f'i{i}_{k}.npy'), d[k])
        # 재질이 쓰는 UV 층(원본 그대로; 변환은 읽는 쪽이 한다)
        names = sorted({s['uv'] for s in list(d['mal']) + list(d['mem']) if s is not None and (s.get('tex', -1) not in (-1, None)) and not s.get('sheet')} - {None},
                       key=str)
        item['uv_names'] = names
        for j, n in enumerate(names):
            np.save(os.path.join(self.path, f'i{i}_uvl{j}.npy'), d['loop_uv'](n))
        self.items.append(item)

    def finish(self, emit_img, alpha_tex):
        emit = {}
        for j, (n, arr) in enumerate((n, a) for n, a in emit_img.items() if a is not None):
            np.save(os.path.join(self.path, f'emit{j}.npy'), arr)
            emit[n] = f'emit{j}.npy'
        json.dump(dict(args=self.args, items=self.items, emit=emit, alpha_tex=alpha_tex),
                  open(os.path.join(self.path, 'index.json'), 'w'))


def read_cache(path):
    """(index, 인스턴스 d 를 하나씩 돌려주는 제너레이터). 배열은 mmap 으로 읽는다"""
    idx = json.load(open(os.path.join(path, 'index.json')))

    def gen():
        for i, it in enumerate(idx['items']):
            d = dict(name=it['name'], src_name=it['src_name'], me_names=it['me_names'], matrix=np.array(it['matrix']),
                     mal=[_spec_from_json(s) for s in it['mal']], mem=[_spec_from_json(s) for s in it['mem']])
            for k in ARRAYS:
                d[k] = np.load(os.path.join(path, f'i{i}_{k}.npy'), mmap_mode='r') if k in it['has'] else None
            for k in ('co', 'lvi', 'nrm', 'tri', 'tmat'):
                d[k] = np.asarray(d[k])
            if d['sheet_sel'] is not None:
                d['sheet_sel'] = np.asarray(d['sheet_sel'])
            if d['uv'] is not None:
                d['uv'] = np.asarray(d['uv'])
            layers = {n: os.path.join(path, f'i{i}_uvl{j}.npy') for j, n in enumerate(it['uv_names'])}
            d['loop_uv'] = lambda n, layers=layers: np.load(layers[n])
            yield d
    return idx, gen()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--result', default='', help='결과 JSON(그룹·메시·알파·통계) 경로. 기본: <cache>/build_result.json')
    p.add_argument('--no-fast', action='store_true')
    o = p.parse_args()
    t0 = time.time()
    os.makedirs(o.out, exist_ok=True)

    def log(msg):
        print(f'BUILD_STEP {time.time() - t0:7.1f}s {msg}', flush=True)

    idx, items = read_cache(o.cache)
    emit_img = {n: np.load(os.path.join(o.cache, f)) for n, f in idx['emit'].items()}
    b = Builder(idx['args'], o.out, log=log, emit_img=emit_img, alpha_tex=list(idx['alpha_tex']), fast_raster=not o.no_fast)
    log('캐시 읽기 시작')
    for d in items:
        b.add_instance(d)
    log('메시 처리 끝')
    groups, meshes = b.write()
    log('meshes.bin 쓰기 끝')
    res = dict(groups=groups, meshes=meshes, alpha_tex=b.alpha_tex, stats=b.stats, build_s=round(time.time() - t0, 2))
    json.dump(res, open(o.result or os.path.join(o.cache, 'build_result.json'), 'w'))


if __name__ == '__main__':
    main()
