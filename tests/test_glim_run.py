"""pipeline/glim_run.py: glim-bake 결과를 운영 후처리가 읽는 이름으로 놓고 진행을 알린다."""
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

PIPE = Path(__file__).resolve().parents[1] / 'pipeline'
sys.path.insert(0, str(PIPE))

import glim_run  # noqa: E402
from bake_progress import read_progress  # noqa: E402


def scene(tmp_path, names):
    d = tmp_path / 'scene'
    d.mkdir()
    groups = [{'name': n, 'res': 16} for n in names]
    groups.append({'name': 'casters', 'res': 16, 'discard': True})
    (d / 'scene.json').write_text(json.dumps({'groups': groups, 'meshes': []}))
    return d


def test_group_table_reads_prefix_and_tile(tmp_path):
    d = scene(tmp_path, ['F1001', 'F1031', 'S1002'])
    assert glim_run.group_table(str(d)) == [(0, 'F', 1001), (1, 'F', 1031), (2, 'S', 1002)]


def test_collect_moves_sheets_to_production_names(tmp_path):
    d = scene(tmp_path, ['F1001', 'S1001'])
    out, raw = tmp_path / 'out', tmp_path / 'raw'
    out.mkdir()
    (out / 'Lightmap-0_Diffuse.exr').write_bytes(b'F')
    (out / 'Lightmap-1_Diffuse.exr').write_bytes(b'S')
    raw.mkdir()
    old = raw / 'Space_Lightmap_combined.1001.exr'
    old.write_bytes(b'old')
    link = tmp_path / 'other_run.exr'
    os.link(old, link)                                  # 다른 실행과 하드 링크로 이어진 옛 파일에는 쓰지 않는다
    moved, missing = glim_run.collect(glim_run.group_table(str(d)), str(out), str(raw))
    assert missing == [] and len(moved) == 2
    assert (raw / 'Furniture_High_combined.1001.exr').read_bytes() == b'F'
    assert (raw / 'Space_Lightmap_combined.1001.exr').read_bytes() == b'S'
    assert link.read_bytes() == b'old'


def test_collect_moves_nothing_when_a_group_is_missing(tmp_path):
    d = scene(tmp_path, ['F1001', 'S1001'])
    out, raw = tmp_path / 'out', tmp_path / 'raw'
    out.mkdir()
    raw.mkdir()
    (out / 'Lightmap-0_Diffuse.exr').write_bytes(b'F')
    (raw / 'Furniture_High_combined.1001.exr').write_bytes(b'old')
    moved, missing = glim_run.collect(glim_run.group_table(str(d)), str(out), str(raw))
    assert missing == ['S1001'] and moved == []
    assert (raw / 'Furniture_High_combined.1001.exr').read_bytes() == b'old'         # 이전 결과 그대로
    assert (out / 'Lightmap-0_Diffuse.exr').exists()


def test_collect_treats_an_empty_file_as_missing(tmp_path):
    d = scene(tmp_path, ['F1001'])
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'Lightmap-0_Diffuse.exr').write_bytes(b'')
    moved, missing = glim_run.collect(glim_run.group_table(str(d)), str(out), str(tmp_path / 'raw'))
    assert missing == ['F1001'] and moved == []


def fake_bake(tmp_path, body):
    exe = tmp_path / 'fake-glim'
    exe.write_text('#!/usr/bin/env bash\n' + body)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


def run_glim(tmp_path, exe, names, progress):
    d = scene(tmp_path, names)
    env = dict(os.environ, BAKE_PROGRESS_FILE=str(progress))
    return subprocess.run([sys.executable, str(PIPE / 'glim_run.py'), '--scene', str(d), '--out', str(tmp_path / 'out'),
                           '--raw', str(tmp_path / 'raw'), '--bin', str(exe), '--report', str(tmp_path / 'r.json')],
                          capture_output=True, text=True, env=env)


def test_run_collects_and_reports_progress(tmp_path):
    exe = fake_bake(tmp_path, '''out=$2; mkdir -p "$out"
for i in 0 1 2; do echo "Processing Lightmap $((i+1))/4"; echo x > "$out/Lightmap-${i}_Diffuse.exr"; done
echo "[ 1.0] 끝: 실행 1.0s"
''')
    progress = tmp_path / 'progress.jsonl'
    done = run_glim(tmp_path, exe, ['F1001', 'F1031', 'S1001'], progress)
    assert done.returncode == 0, done.stderr
    assert 'GLIM_DONE' in done.stdout
    state = read_progress(str(progress))
    assert state['furniture']['total'] == 1 and state['furniture']['completed'] == 1      # 뒷면 시트(1031)는 세지 않는다
    assert state['space']['total'] == 1 and state['space']['completed'] == 1
    assert (tmp_path / 'raw' / 'Furniture_High_combined.1031.exr').exists()
    assert json.loads((tmp_path / 'r.json').read_text())['files'] == 3


def test_run_fails_when_glim_fails(tmp_path):
    exe = fake_bake(tmp_path, 'echo "panicked: no Vulkan device"; exit 3\n')
    done = run_glim(tmp_path, exe, ['F1001'], tmp_path / 'p.jsonl')
    assert done.returncode == 3
    assert 'no Vulkan device' in done.stderr


def test_run_fails_when_a_sheet_is_missing(tmp_path):
    exe = fake_bake(tmp_path, 'mkdir -p "$2"; echo x > "$2/Lightmap-0_Diffuse.exr"\n')
    done = run_glim(tmp_path, exe, ['F1001', 'S1001'], tmp_path / 'p.jsonl')
    assert done.returncode == 3
    assert 'S1001' in done.stderr


def test_run_fails_when_denoise_wanted_but_oidn_failed(tmp_path):
    d = tmp_path / 'scene'
    d.mkdir()
    (d / 'scene.json').write_text(json.dumps({'groups': [{'name': 'F1001', 'res': 16, 'denoise': True}], 'meshes': []}))
    exe = fake_bake(tmp_path, 'mkdir -p "$2"; echo "Failed to load Open Image Denoise"; echo x > "$2/Lightmap-0_Diffuse.exr"\n')
    done = subprocess.run([sys.executable, str(PIPE / 'glim_run.py'), '--scene', str(d), '--out', str(tmp_path / 'out'),
                           '--raw', str(tmp_path / 'raw'), '--bin', str(exe)], capture_output=True, text=True)
    assert done.returncode == 4
    assert 'OIDN' in done.stderr
    assert not (tmp_path / 'raw' / 'Furniture_High_combined.1001.exr').exists()


def test_oidn_failure_is_ignored_when_denoise_is_off(tmp_path):
    d = tmp_path / 'scene'
    d.mkdir()
    (d / 'scene.json').write_text(json.dumps({'groups': [{'name': 'F1001', 'res': 16, 'denoise': False}], 'meshes': []}))
    exe = fake_bake(tmp_path, 'mkdir -p "$2"; echo "Failed to load Open Image Denoise"; echo x > "$2/Lightmap-0_Diffuse.exr"\n')
    done = subprocess.run([sys.executable, str(PIPE / 'glim_run.py'), '--scene', str(d), '--out', str(tmp_path / 'out'),
                           '--raw', str(tmp_path / 'raw'), '--bin', str(exe)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
