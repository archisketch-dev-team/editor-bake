"""GLIM 굽기 단계: glim-bake 를 돌리고 결과를 운영 후처리가 읽는 이름으로 놓는다.

python3 pipeline/glim_run.py --scene <내보낸 폴더> --out <GLIM 출력 폴더> --raw <RAW 폴더> --bin <glim-bake> [--report 파일]

- scene.json 의 그룹 순서(= glim 출력 Lightmap-<번호>_Diffuse.exr)를 읽어, S<타일>/F<타일> 그룹의 EXR 을
  <RAW>/Space_Lightmap_combined.<타일>.exr, <RAW>/Furniture_High_combined.<타일>.exr 로 옮긴다.
  EXR 알파는 구워진(덮인) 텍셀이다(combined_post.py 가 알파 0 텍셀을 이웃으로 채운다). 타일+30(B_ROWS) 은 뒷면 시트.
- glim-bake 가 찍는 "Processing Lightmap k/n" 로 진행(space / furniture 타일)을 bake_progress 에 알린다.
- 표준 라이브러리만 쓴다(운영 이미지의 python3).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake_progress import report  # noqa: E402

PREFIX = {'S': 'Space_Lightmap_combined', 'F': 'Furniture_High_combined'}
STAGE = {'S': 'space', 'F': 'furniture'}
# glim-bake 는 OIDN 이 안 되면 로그만 남기고 노이즈 있는 채로 저장한다. 노이즈 제거를 켠 굽기에서는 이것을 실패로 본다.
OIDN_FAIL = re.compile(r'Failed to load Open Image Denoise|Denoise Failed|OIDN error|OIDN: failed')
BACK_FROM = 1031        # 1001 + 10 * B_ROWS(3): 이 번호부터는 뒷면 시트


def group_table(scene_dir):
    """[(그룹 번호, 접두어 S/F, 타일 번호)] 굽는 그룹만 (casters 같은 discard 그룹 제외)"""
    scene = json.load(open(os.path.join(scene_dir, 'scene.json')))
    rows = []
    for i, g in enumerate(scene['groups']):
        m = re.fullmatch(r'([SF])(\d{4})', g['name'])
        if m and not g.get('discard'):
            rows.append((i, m.group(1), int(m.group(2))))
    return rows


def wants_denoise(scene_dir):
    scene = json.load(open(os.path.join(scene_dir, 'scene.json')))
    return any(g.get('denoise') for g in scene['groups'] if not g.get('discard'))


def collect(rows, out_dir, raw_dir):
    """Lightmap-<번호>_Diffuse.exr 를 RAW 이름으로 옮긴다. 옮긴 파일 목록과 빠진 그룹을 돌려준다.

    먼저 예상한 파일이 모두 있고 비어 있지 않은지 본다. 하나라도 빠졌으면 아무것도 옮기지 않는다
    (후처리가 일부 타일만 새 것인 raw 를 읽지 않게). os.replace 는 대상 이름을 새 파일로 바꾸므로
    다른 실행과 하드 링크로 이어진 옛 파일에는 쓰지 않는다."""
    os.makedirs(raw_dir, exist_ok=True)
    plan, missing = [], []
    for i, tag, tile in rows:
        src = os.path.join(out_dir, f'Lightmap-{i}_Diffuse.exr')
        if not os.path.exists(src) or os.path.getsize(src) == 0:
            missing.append(f'{tag}{tile}')
        else:
            plan.append((src, os.path.join(raw_dir, f'{PREFIX[tag]}.{tile}.exr')))
    if missing:
        return [], missing
    for src, dst in plan:
        os.replace(src, dst)
    return [dst for _, dst in plan], []


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scene', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--raw', required=True)
    p.add_argument('--bin', required=True)
    p.add_argument('--report', default='')
    p.add_argument('--log', default='')
    A = p.parse_args()

    rows = group_table(A.scene)
    front = [r for r in rows if r[2] < BACK_FROM]       # 진행 표시는 앞면 타일만 센다(뒷면 시트는 같은 묶음)
    totals = {'S': sum(1 for r in front if r[1] == 'S'), 'F': sum(1 for r in front if r[1] == 'F')}
    for tag, n in totals.items():
        if n:
            report(STAGE[tag], total=n, tiles=[])
    done = {'S': set(), 'F': set()}
    os.makedirs(A.out, exist_ok=True)
    log = open(A.log, 'w') if A.log else None
    started = time.time()
    cmd = [A.bin, A.scene, A.out]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', bufsize=1)
    tail, bench, seen, oidn_errors = [], '', 0, []
    for line in proc.stdout:
        if log:
            log.write(line)
        tail.append(line.rstrip())
        del tail[:-60]
        if OIDN_FAIL.search(line):
            oidn_errors.append(line.strip())
        if 'Benchmarks:' in line:
            bench = line.strip()
        m = re.search(r'Processing Lightmap (\d+)/(\d+)', line)
        if m:
            k = int(m.group(1))
            # k 번째를 처리하기 시작했다는 뜻이므로 그 앞 그룹은 끝났다고 본다 (뒤에서 한꺼번에 저장되는 것도 있다)
            for i, tag, tile in front:
                if i < k - 1 and tile not in done[tag]:
                    done[tag].add(tile)
                    report(STAGE[tag], tiles=[tile])
            seen = max(seen, k)
    rc = proc.wait()
    if log:
        log.close()
    seconds = time.time() - started
    if rc != 0:
        print('---- glim-bake 마지막 줄 ----', file=sys.stderr)
        print('\n'.join(tail[-40:]), file=sys.stderr)
        print(f'glim-bake 실패 (종료 코드 {rc})', file=sys.stderr)
        return rc
    if oidn_errors and wants_denoise(A.scene):
        print('GLIM 노이즈 제거(OIDN)가 실패했다 (EB_GLIM_DENOISE=0 이면 기존 노이즈 제거로 처리):', file=sys.stderr)
        print('\n'.join(oidn_errors[:5]), file=sys.stderr)
        return 4
    moved, missing = collect(rows, A.out, A.raw)
    if missing:
        print(f'glim-bake 결과가 빠진 그룹: {missing}', file=sys.stderr)
        return 3
    for i, tag, tile in front:
        if tile not in done[tag]:
            report(STAGE[tag], tiles=[tile])
    info = {'seconds': round(seconds, 1), 'groups': len(rows), 'files': len(moved),
            'device': next((l for l in tail if 'Vulkan' in l or 'GPU' in l), ''), 'benchmarks': bench,
            'finished': next((l for l in reversed(tail) if '끝:' in l), '')}
    if A.report:
        json.dump(info, open(A.report, 'w'), ensure_ascii=False, indent=1)
    print('GLIM_DONE', json.dumps({k: info[k] for k in ('seconds', 'groups', 'files', 'finished')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
