#!/usr/bin/env python3
"""GLIM 면 방향 판정 (EB_GLIM_ORIENT=glim): Cycles orient_probe 대신 GLIM 으로 판정한다. Blender 를 띄우지 않는다.

orient_probe.py 와 같은 판정이다. 바뀌는 것은 면마다 앞·뒤 빛을 재는 굽기뿐이다.
  1. glim_export 가 남긴 메시 캐시(--mesh-cache)로 탐침 장면을 만든다: 가구 그룹은 낮은 해상도, 양면 텍셀(two_sided).
     Cycles 탐침의 뒷면 복사본(FLIP_GAP 뒤) 대신 GLIM 이 같은 UV 로 뒷면 텍셀을 굽는다 (Lightmap-<n>_Back.exr).
  2. 삼각형 가운데 텍셀의 앞(F)·뒤(B) 빛을 읽고, orient_parts.parts(consistent=True) 와 같은 영역마다 면적 가중으로 투표한다.
     뒤집기: B > 1.5 F 이고 (B - F) / 면적 > 0.05 x 중앙값. 열린 시트: min > 0.25 max 이고 max > 0.05 x 중앙값 (orient_probe 와 같은 값).
  3. 뒤집을 삼각형의 감김과 코너 노멀을 바꾸고, 시트 삼각형에 뒷면 복사본을 붙여(glim_build sheet_sel) 최종 meshes.bin 을 다시 쓴다.
최종 굽기는 예전처럼 한쪽 면만 굽는다.

사용: <python with numpy + OpenEXR> glim_orient.py --cache <메시 캐시> --scene <내보낸 장면> --bin <양면 텍셀을 지원하는 glim-bake>
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glim_build  # noqa: E402

RATIO = 1.5          # orient_probe.probe_and_orient ratio
MIN_GAIN = 0.05      # (B - F) / area > MIN_GAIN x median
SHEET_MIN = 0.25     # open sheet: min side > SHEET_MIN x max side
T0 = time.time()


def log(msg):
    print(f'ORIENT_STEP {time.time() - T0:7.1f}s {msg}', flush=True)


def components(n, e1, e2):
    """orient_parts._components 와 같다 (union-find, pointer jumping)"""
    lab = np.arange(n, dtype=np.int64)
    for _ in range(64):
        while True:
            nl = lab[lab]
            if (nl == lab).all():
                break
            lab = nl
        la, lb = lab[e1], lab[e2]
        diff = la != lb
        if not diff.any():
            break
        lab[np.maximum(la[diff], lb[diff])] = np.minimum(la[diff], lb[diff])
    return lab


def tri_parts(co, lvi, tri):
    """orient_parts.parts(me, consistent=True) 를 삼각형에서 한다: 같은 자리(0.01 mm) 정점은 하나로 보고, 두 삼각형이
    한 모서리를 반대 방향으로 감을 때만(일관된 다양체 모서리) 잇는다. 한 다각형의 삼각형들은 대각선으로 이어진다"""
    co = co.reshape(-1, 3)
    q = np.round((co - co.min(0)) / 1e-4).astype(np.int64)
    _, vid = np.unique((q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2], return_inverse=True)
    vid = vid.ravel().astype(np.int64)
    nvid = int(vid.max()) + 1
    a = vid[lvi[tri]]                          # (nt, 3) 코너의 정점
    b = np.roll(a, -1, axis=1)
    nt = len(tri)
    fwd = (a < b).ravel()
    key = (np.minimum(a, b) * nvid + np.maximum(a, b)).ravel()
    owner = np.repeat(np.arange(nt), 3)
    o = np.argsort(key, kind='stable')
    key = key[o]
    same = key[1:] == key[:-1]
    first = np.r_[True, ~same]
    two = np.flatnonzero(first[:-1] & same & np.r_[~same[1:], True])
    ds = fwd[o]
    ok = ds[two] != ds[two + 1]
    e1, e2 = owner[o[two[ok]]], owner[o[two[ok] + 1]]
    lab = components(nt, e1, e2)
    _, part = np.unique(lab, return_inverse=True)
    return part.ravel()


def read_exr(p):
    """(h, w, 4) float32, 파일 순서 그대로 (0행이 위)"""
    import OpenEXR
    ch = OpenEXR.File(p).channels()
    if 'RGBA' in ch:
        return np.asarray(ch['RGBA'].pixels, np.float32)
    rgb = np.asarray(ch['RGB'].pixels, np.float32)
    return np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,), np.float32)], 2)


def probe_scene(idx, items, scene_dir, probe_dir, a):
    """탐침 장면: 가구(F) 그룹은 a.probe_px, 공간(S) 은 a.space_px, 가구 메시는 two_sided, 시트 복사본 없음"""
    if os.path.isdir(probe_dir):
        shutil.rmtree(probe_dir)
    os.makedirs(probe_dir)
    scene = json.load(open(os.path.join(scene_dir, 'scene.json')))
    # 하늘은 링크, 알파 텍스처는 복사 (빌더가 같은 이름으로 다시 쓸 수 있어 링크면 원본이 바뀐다)
    for f in os.listdir(scene_dir):
        if f in ('scene.json', 'meshes.bin', 'export_info.json') or f.startswith('emission_'):
            continue
        src = os.path.join(scene_dir, f)
        if os.path.isfile(src):
            if f.startswith('sky'):
                os.symlink(os.path.abspath(src), os.path.join(probe_dir, f))
            else:
                shutil.copyfile(src, os.path.join(probe_dir, f))
    args = dict(idx['args'])
    args['res_prefix'] = f'S={a.space_px},F={a.probe_px}'
    args['res_map'] = ''
    args['sheet_flip'] = 0
    emit_img = {n: np.load(os.path.join(a.cache, f)) for n, f in idx['emit'].items()}
    b = glim_build.Builder(args, probe_dir, log=lambda m: None, emit_img=emit_img, alpha_tex=list(idx['alpha_tex']))
    for d in items:
        d['sheet_sel'] = None
        b.add_instance(d)
    groups, meshes = b.write()
    for m in meshes:
        g = groups[m['group']]
        if g['name'].startswith('F'):
            m['two_sided'] = True
    cfg = dict(scene['config'])
    for k in ('direct_light_samples', 'indirect_samples', 'direct_emission_samples'):
        cfg[k] = a.samples
    # 새는 텍셀 옮기기(leak detection)는 끈다: 낮은 해상도에서는 닫힌 물체 모서리의 뒷면 텍셀이 밖으로 옮겨져 밝게 재진다
    # (그러면 닫힌 물체가 열린 시트로 판정된다). Cycles 탐침에도 이 보정이 없다
    cfg['leak_detection'] = bool(a.leak)
    doc = dict(scene, config=cfg, groups=groups, meshes=meshes,
               alphas=[{k: t[k] for k in ('file', 'w', 'h')} for t in b.alpha_tex])
    json.dump(doc, open(os.path.join(probe_dir, 'scene.json'), 'w'))
    return groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', required=True)
    p.add_argument('--scene', required=True)
    p.add_argument('--bin', required=True)
    p.add_argument('--work', required=True, help='탐침 장면과 출력 폴더')
    p.add_argument('--probe-px', type=int, default=512)
    p.add_argument('--space-px', type=int, default=256)
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--leak', type=int, default=0, help='1: 탐침에서도 GLIM leak detection 을 켠다')
    p.add_argument('--report', default='')
    p.add_argument('--flip-from', default='', help='시험용: 판정 대신 이 npz 의 flip/sheet 배열(인스턴스 이름별)을 쓴다')
    p.add_argument('--save-decision', default='', help='판정(인스턴스 이름별 flip/sheet/region)을 npz 로 저장')
    a = p.parse_args()

    idx, items = glim_build.read_cache(a.cache)
    tag_of = dict(kv.split('=') for kv in idx['args']['group_tag'].split(',') if kv)
    probe_dir, out_dir = os.path.join(a.work, 'scene'), os.path.join(a.work, 'out')
    info = {}
    decision = {}
    if a.flip_from:
        z = np.load(a.flip_from)
        for k in z.files:
            name, kind = k.rsplit('|', 1)
            decision.setdefault(name, {})[kind] = z[k]
    else:
        groups = probe_scene(idx, items, a.scene, probe_dir, a)
        log(f'탐침 장면 {len(groups)} 그룹')
        os.makedirs(out_dir, exist_ok=True)
        tb = time.time()
        with open(os.path.join(a.work, 'probe.log'), 'w') as lf:
            rc = subprocess.call([a.bin, probe_dir, out_dir], stdout=lf, stderr=subprocess.STDOUT)
        if rc != 0:
            raise SystemExit(f'탐침 glim-bake 실패 (종료 코드 {rc}, {a.work}/probe.log)')
        info['probe_bake_s'] = round(time.time() - tb, 1)
        log('탐침 굽기 끝')
        img = {}
        for gi, g in enumerate(groups):
            if g['name'].startswith('F') and not g.get('discard'):
                fr = os.path.join(out_dir, f'Lightmap-{gi}_Diffuse.exr')
                bk = os.path.join(out_dir, f'Lightmap-{gi}_Back.exr')
                if not (os.path.exists(fr) and os.path.exists(bk)):
                    raise SystemExit(f'탐침 결과가 빠졌다: 그룹 {g["name"]} (two_sided 를 아는 glim-bake 인가?)')
                img[int(g['name'][1:])] = (read_exr(fr), read_exr(bk))
        log(f'탐침 그림 {len(img)} 타일 읽음')
        flipped_rows = None
        _, items = glim_build.read_cache(a.cache)
        for d in items:
            if d['uv'] is None or tag_of.get(d['src_name']) != 'F':
                continue
            tri, uv = d['tri'], d['uv']
            nt = len(tri)
            c = uv[tri].mean(axis=1)
            tu, tv = np.floor(c[:, 0]).astype(int), np.floor(c[:, 1]).astype(int)
            tile = 1001 + tu + 10 * tv
            lu, lv = c[:, 0] - tu, c[:, 1] - tv
            fa, fb, cov = np.zeros(nt, np.float32), np.zeros(nt, np.float32), np.zeros(nt, bool)
            for tl in np.unique(tile):
                if int(tl) not in img:
                    continue
                F, B = img[int(tl)]
                s = tile == tl
                h, w = F.shape[:2]
                x = np.clip((lu[s] * w).astype(int), 0, w - 1)
                # GLIM 그림의 행 방향: 덮인 텍셀(알파)이 더 많이 맞는 쪽 (첫 타일에서 정한다)
                if flipped_rows is None:
                    yb = np.clip((lv[s] * h).astype(int), 0, h - 1)
                    yt = np.clip(((1 - lv[s]) * h).astype(int), 0, h - 1)
                    flipped_rows = (F[yt, x, 3] > 0).mean() >= (F[yb, x, 3] > 0).mean()
                    info['rows_top_first'] = bool(flipped_rows)
                y = np.clip((((1 - lv[s]) if flipped_rows else lv[s]) * h).astype(int), 0, h - 1)
                fa[s] = F[y, x, :3].mean(-1)
                fb[s] = B[y, x, :3].mean(-1)
                cov[s] = (F[y, x, 3] > 0) | (B[y, x, 3] > 0)
            m3 = np.asarray(d['matrix'], np.float64)[:3, :3]
            pos = d['co'].reshape(-1, 3)[d['lvi'][tri]].astype(np.float64) @ m3.T
            area = 0.5 * np.linalg.norm(np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]), axis=1)
            reg = tri_parts(d['co'], d['lvi'], tri)
            nr = int(reg.max()) + 1
            Fs = np.bincount(reg, area * fa, nr)
            Bs = np.bincount(reg, area * fb, nr)
            A_ = np.maximum(np.bincount(reg, area, nr), 1e-12)
            ref = float(np.median(fa[fa > 0])) if (fa > 0).any() else 1.0
            flip_reg = (Bs > RATIO * Fs) & ((Bs - Fs) / A_ > MIN_GAIN * ref)
            fm, bm = Fs / A_, Bs / A_
            sheet_reg = (np.minimum(fm, bm) > SHEET_MIN * np.maximum(fm, bm)) & (np.maximum(fm, bm) > MIN_GAIN * ref)
            flip, sheet = flip_reg[reg], sheet_reg[reg]
            decision[d['name']] = dict(flip=flip, sheet=sheet, region=reg.astype(np.int32), fa=fa, fb=fb, area=area.astype(np.float32))
            info.setdefault('instances', []).append(dict(
                name=d['name'], triangles=nt, regions=nr, regions_flipped=int(flip_reg.sum()), triangles_flipped=int(flip.sum()),
                flipped_area_share=round(float(area[flip].sum() / max(area.sum(), 1e-12)), 4),
                sheet_area_share=round(float(area[sheet].sum() / max(area.sum(), 1e-12)), 4),
                uncovered_share=round(float((~cov).mean()), 4)))
        log('판정 끝')
    if a.save_decision:
        np.savez(a.save_decision, **{f'{n}|{k}': v for n, dd in decision.items() for k, v in dd.items()})

    # 최종 meshes.bin: 뒤집을 삼각형은 감김(코너 순서)과 코너 노멀을 바꾸고, 시트 삼각형은 뒷면 복사본을 붙인다
    idx, items = glim_build.read_cache(a.cache)
    emit_img = {n: np.load(os.path.join(a.cache, f)) for n, f in idx['emit'].items()}
    b = glim_build.Builder(idx['args'], a.scene, log=lambda m: None, emit_img=emit_img, alpha_tex=list(idx['alpha_tex']))
    for d in items:
        dd = decision.get(d['name'])
        if dd is not None:
            flip = dd['flip'].astype(bool)
            tri = d['tri'].copy()
            tri[flip] = tri[flip][:, ::-1]
            nrm = d['nrm'].reshape(-1, 3).copy()
            fl = np.unique(d['tri'][flip].ravel())
            nrm[fl] = -nrm[fl]
            d['tri'], d['nrm'] = tri, nrm
            d['sheet_sel'] = dd['sheet'].astype(bool) if 'sheet' in dd else d['sheet_sel']
        b.add_instance(d)
    groups, meshes = b.write()
    scene = json.load(open(os.path.join(a.scene, 'scene.json')))
    scene.update(groups=groups, meshes=meshes, alphas=[{k: t[k] for k in ('file', 'w', 'h')} for t in b.alpha_tex])
    json.dump(scene, open(os.path.join(a.scene, 'scene.json'), 'w'), indent=1)
    info['total_s'] = round(time.time() - T0, 1)
    log('최종 meshes.bin 다시 씀')
    print('GLIM_ORIENT', json.dumps(info, ensure_ascii=False), flush=True)
    if a.report:
        json.dump(info, open(a.report, 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
