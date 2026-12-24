# editor-bake

아키스케치 웹 에디터의 bake 기능. 에디터에서 bake 버튼을 누르면 high / low 모드 중 하나로 가구를 보여준다.

- high: 재질별 PBR 텍스처(1K)에 AO를 BaseColor에 곱해 구운 결과
- low: Render_Studio.blend(방향성 없는 스튜디오 조명)에서 구운 조명 아틀라스

## 목표 구조

- 모든 업로드 포맷(SKP, MAX, ZIP glTF/OBJ, GLB, M3D, BLEND, 이펙터 수정본)이 같은 결과물을 만든다.
- blend가 아닌 입력은 업로드 때 만든 glTF(`RENDER/{ts}/{id}.gltf`)를 bake 입력으로 쓴다. blend는 원본 blend를 쓴다.
- 결과는 파일 하나: gltf_low 형상에 UV 2채널.
  - `TEXCOORD_0`: high 재질별 PBR 텍스처
  - `TEXCOORD_1`: low 조명 아틀라스
- 업로드 때 생성해 S3 가구 저장소의 bake 폴더에 저장한다. 없으면 bake 버튼을 누를 때 만들어 저장한다.

## low 형상·해상도 규칙

- 원본 10,000면 미만: 25%, 최대 8,000면, 1K
- 원본 10,000면 이상: 50%, 8,000~20,000면, 2K

## 현재 상태

로컬 테스트 단계. bake 코드는 render-package-fast `feat/bake-high-low` 브랜치에서 작업 중이다.

## 공간·가구 라이트맵 bake

공간과 가구를 흰 재질로 바꿔 Cycles Combined bake 한 번으로 조명·그림자를 굽고, three.js 뷰어용 GLB·Lightmap을 만든다. 모든 단계는 이 저장소의 `pipeline/`, `qa/`만 쓴다.

### 실행

```bash
cp config/example.env config/local.env     # 경로를 이 PC / 서버에 맞게 수정 (git 무시 파일)
./run_pipeline.sh                           # 전체
./run_pipeline.sh --from bake_space --to qa # 일부 단계만
./run_pipeline.sh --fresh-cache --verify-warm --config other.env
```

- 단계: `space_unwrap space_prebake furn_unwrap repack furn_prebake bake_space bake_furniture post denoise web qa`
- 결과: `$EB_RUN_ROOT/` 아래 `prebake/`, `bake/{raw,post,dn,png}/`, `web/`, `qa/`, `logs/`
- `logs/pipeline.log`(설정·커밋·단계 결과), `logs/<단계>.log`, `logs/steps.tsv`(단계, 초, 종료코드). 단계가 실패하면 바로 멈추고 로그 끝부분을 남긴다.
- 경로는 Linux 경로 또는 WSL에서 Windows 경로(`C:\...`)를 쓸 수 있다. Windows `blender.exe`로 denoise 하면 인자를 `wslpath -w`로 바꿔 넘긴다.
- `--fresh-cache`: 실행 폴더 아래 `model_cache_test/`만 비운다. `.eb_test_cache` 표시 파일이 없거나, 실행 폴더 밖이거나, `EB_MODEL_CACHE_PROTECTED`와 겹치면 지우지 않고 멈춘다.
- `--verify-warm`: 채운 캐시로 가구 unwrap을 한 번 더 돌려 형상·재질 번호·UV2·Atlas 해시가 같아야 통과한다.

### 단계별 내용과 시간 (2026-11-17, RTX 5080, CUDA, 가구 128spp / 공간 64spp)

| 단계 | 스크립트 | 시간(초) |
|---|---|---|
| 공간 unwrap | `space_lm.py unwrap` 또는 `EB_SPACE_UNWRAP` 복사 + `space_drop_flat.py` | 0.4 + 7 |
| 공간 prebake | `space_lm.py bake` (`LM_PREBAKE_ONLY=1`), `white_materials.py` (공간 기준 그룹 `assets/bake_white_space.blend`), `space_repack.py` | 22 |
| 가구 unwrap | `furn_lm.py unwrap` (모델 캐시 `mc4`) | cold 736 / warm 75 |
| Atlas 배치 | `lm_repack.py` (UV2는 그대로, 가구별 scale/offset만) | 31 |
| 가구 prebake | `furn_lm.py bake` (`LM_PREBAKE_ONLY=1`), `white_materials.py`, `normals_fix.py`, `space_repack.py` | 41 |
| 공간 bake | `combined_setup.py` | 83~92 |
| 가구 bake | `combined_setup.py` + `orient_probe.py` (방향 probe, alpha, 양면 sheet) | 554 |
| 채우기 | `combined_post.py` | 56 + 14 |
| denoise / PNG | `gpu_dn_win.py`, `exr_to_agx_png.py` | 23 / 46 |
| 웹 GLB | `furn_web.py` (numpy 분할) | 41~44 |
| 웹 압축 | `web_opt.py` (gltfpack + toktx) | 50~57 |
| QA | `glb_atlas_check.py`, `combined_result.py`, `qa_render.py`, `qa_compare.py` | 100 |

### 의존성과 버전

| 항목 | 버전 | 설정 |
|---|---|---|
| Blender | 5.2.1 (다른 버전이면 실행 거부) | `EB_BLENDER` |
| SimpleBake 애드온 | 2.8.4 (`bake` 단계에서 설정만 사용, bake 자체는 Cycles 직접 호출) | `EB_SIMPLEBAKE_PARENT` |
| UVPackmaster 4 | 4.1.3 (Blender 사용자 애드온 폴더에 설치, `auto_chart.py`·`space_lm.py`) | Blender 설정 |
| gltfpack | 1.3 | `EB_WEBOPT_TOOLS` |
| KTX-Software (toktx) | 4.4.2 | `EB_WEBOPT_TOOLS` |
| Python (web_opt) | 3.10, Pillow 12.2, numpy 2.2 | 시스템 `python3` |
| policy 모듈 | render-package-fast `feat/bake-high-low` 104c87d + 로컬 미커밋 변경 | `EB_POLICY_DIR`, `FURN_MODE=low`일 때만 필요 |
| GPU | `EB_DEVICE=AUTO`(OptiX 장치가 있으면 OptiX, 없으면 CUDA), `EB_GPU_IDS` | 이 PC는 OptiX 초기화 실패(오류 7804)로 CUDA |

### 캐시

- 모델 캐시(`mc4`): 형상 + 모든 UV 층 + corner normal + 재질 번호 + |scale| + 규칙 값으로 키를 만든다. `.blend` 다음 `.json`을 써서 json이 완료 표시다.
- 예전 `UV2_CACHE`(.npy)는 메시 이름이 키라 다른 모델이 같은 이름·loop 수면 잘못 재사용될 수 있었다. 모델 캐시를 쓰는 실행에서는 더 이상 읽지 않는다. `LM_MODEL_CACHE=0`일 때만 `LM_UV2_CACHE`를 설정하면 쓰고, 키는 형상 + UV1 해시다. `qa/key_test.py`가 확인한다.
- `lm_repack.py`는 `LM_REPACK_REUNWRAP`가 켜져 있으면 실패하고, 결과 Atlas가 `UV2_Model`의 scale/offset인지 확인한다.

### prebake 스크립트를 Blender 하나로 (`EB_BLENDER_CHAIN`, 기본 1)

공간 prebake(`space_lm.py bake` → `white_materials.py` → `space_repack.py`)와 가구 prebake(`furn_lm.py bake` → `white_materials.py` →
`normals_fix.py` → `space_repack.py`)는 앞 스크립트가 저장한 `.blend`를 다음 스크립트가 바로 다시 여는 구조라,
`pipeline/blender_chain.py`가 같은 Blender 안에서 차례로 돌리며 그 넘겨주기 저장·읽기만 건너뛴다. 스크립트 자체는 그대로다.

- 쓰지 않는 중간 파일: `space/space_bake_working.blend`, `prebake/space_prebake_white.blend`, `prebake/furniture_prebake.blend`,
  `prebake/furniture_prebake_white.blend`(예전 실행이 남긴 것은 지운다). 단계 결과(`space_prebake_4k_white.blend`, `furniture_prebake_nf.blend`)는 그대로 쓴다.
- 단계 캐시: 켜면 두 단계 키에 실행기 해시가 더해진다(0이면 예전 키 그대로). 스크립트 하나가 실패하면 단계 전체가 실패(종료 코드 1)하고 키를 남기지 않아 다음 실행에서 단계를 다시 돈다.
- `logs/<단계>.log`에 스크립트별 시간(`BLENDER_CHAIN_STEP`)이 남는다. `steps.tsv`에는 단계 한 줄만 남는다.
- 되돌리기: `EB_BLENDER_CHAIN=0`(스크립트마다 Blender 하나, 중간 파일 저장).
- 측정(2026-12-08, eb-uv25 가구 410만 삼각형 입력 사본, ext4, Blender 5.3.0, RTX 5080 PC): 공간 prebake 21.8초 → 8.8초, 가구 prebake 46.2초 → 21.8초(예전 3회 / 체인 4~5회 평균).
  최대 RSS 공간 4.3~4.6GB → 4.2~4.5GB, 가구 5.6~5.7GB → 5.7~5.9GB. GPU는 쓰지 않는다(VRAM 변화 0.2GB 이하).
  축소 입력(eb-uv25에서 가구 부품 40개·136만 면만 남긴 측정용 파생본, 원래 소형 장면 실행 폴더는 남아 있지 않음): 공간 12.8초 → 4.9초, 가구 24.0초 → 10.9초(각 3회 평균).
  결과 비교: 두 결과 파일의 메시(정점·면·corner normal·모든 속성과 UV), 재질·노드 그룹·월드 노드, 이미지, 오브젝트, 장면·Cycles·bake 설정, 장면 사용자 속성이 모두 같고 `space_uv_pack.npz`는 바이트까지 같다.

### 흰 재질 기준

- 공간: `assets/bake_white_space.blend`의 `BAKE_WHITE` (AO Distance 7 바탕색, 창·구멍 Transmission). 사용자가 의도해 정한 공간 bake 기준이다.
- 가구: `white_materials.py`가 만드는 단순 흰색 그룹.
- 두 그룹을 하나로 합치지 않는다. AO 거리·조명 값을 바꿀 때는 지금 결과와 이미지 A/B 비교를 먼저 한다.

### GPU 페이지 분할 (`EB_PAGE_GROUPS`)

- 설정 실행 1회(방향 probe, setup blend 저장, alpha) 뒤에 페이지 묶음마다 작업자 하나가 같은 setup blend를 열고 그 페이지만 bake한다 (`LM_TILES`, `LM_NO_SAVE`). 장면 전체를 불러오므로 그림자는 모든 공간·가구에서 받는다.
- 작업자 k는 `EB_GPU_IDS`의 k번째(나머지 순환) GPU를 쓴다. `EB_PAGE_PARALLEL=1`이면 동시에 띄운다.
- 11-17 1 GPU 순차 실측: 한 번에 bake한 결과와 픽셀 차이 최대 3.4e-5, QA 7개 화면 값이 같았다.

### 웹 출력 상태 (`bake_status.json`)

- `baking` → (`EB_PREVIEW_WEB`의 `atlas_hash`가 같으면) `preview_ready` → `baked_ready`(GLB + PNG, Atlas 검사 통과) → `optimized_ready`(meshopt GLB, KTX2). 실패하면 실패한 단계 이름과 함께 `failed`.
- `EB_WEB_ASYNC=1`이면 `web_opt`를 뒤에서 돌리고 QA를 먼저 진행한다.

### 반복 가구 인스턴싱 (`furn_inst.py`, `EB_FURN_INSTANCE=1`)

- bake는 그대로 한 메시로 굽는다. 웹 출력에서만 같은 제품 배치를 묶는다.
- 묶는 조건: 면·재질·UV·`UV2_Model` 순서가 첫 배치와 같고, 위치가 첫 배치의 affine 복사(0.2mm 이내)이고, Atlas UV가 `UV2_Model × (su, sv) + (ou, ov)`(0.08px 이내)인 배치. 거울 재질 제품은 묶지 않는다.
- 결과: `furniture_inst.glb`(제품별 형상 1벌, `TEXCOORD_1` = `UV2_Model`)와 manifest `furniture_inst.groups[].instances[]`(행렬, `lm`, 타일). 뷰어는 `atlas = UV2 × lm.xy + lm.zw`로 읽는다.
- LOD: LOD1은 라이트맵 섬 경계 고정 5mm, LOD2는 섬 경계를 풀고 `EB_INST_LOD2_ERROR`(1cm), 5cm 미만 조각 제외, 불투명 재질은 정점 색으로 한 메시에 합친다.
- 뷰어는 (제품, LOD, 라이트맵 타일, 방 프로브)마다 InstancedMesh 하나로 그리고, 배치마다 시야 밖은 빼고 LOD를 따로 고른다.
- 사무실 1p-kTB62TB6DyX4(2026-11-25): 31개 제품 636곳, 가구 1,933만 면 중 1,738만 면이 형상 61만 면으로 줄었다. LOD0 다운로드 291MB → 39MB(28.7 + 10.7).
- Blender로 의자 LOD를 비교한 결과: LOD1(5mm)은 LOD0과 같았고, LOD2를 5cm로 줄이면 등받이가 휘었다(실루엣 85%). 1cm는 99%. Blender Decimate는 같은 면 수에서 실루엣 62%.

### texel 유효성

- bake 이미지에 alpha를 두고 0으로 지운다. Cycles가 쓴 texel은 alpha 1이 된다 (`combined_setup.py`).
- `combined_post.py`는 alpha 0(미기록)과, 기록됐지만 RGB가 정확히 0인 texel을 채운다. 후자는 다른 형상 안이나 아래에 묻힌 면이다. 128spp 간접광에서 실제 그림자는 0이 되지 않는다 (아래 보고서 수치).

### 기타 파일

- `qa/bake_timing.py`: `--debug-cycles` 로그 + `lib/gpu_monitor.sh` 기록으로 단계별 시간, VRAM 최대치, GPU/CPU 사용률
- `qa/glb_atlas_check.py`: GLB의 `TEXCOORD_1`이 bake에 쓴 Atlas UV와 같은지 (`baked_ready` 조건)
- `qa/planner_compat.sh` + `web/plannertest/`: Planner loader를 git ref(develop, PR 브랜치) 그대로 꺼내 비교
- `docs/async_web_export.md`: 비동기 웹 출력 상태·API·파일 계약 설계
- `docs/gpu_bake_split.md`: GPU bake 구간별 측정, 페이지 분할 결과, 1/2/4 GPU 예상과 측정 계획

### 알려진 제약

- 원래 입력 `test.blend`가 없어 공간 unwrap은 기존 `space_unwrap.blend`(`EB_SPACE_UNWRAP`)로 시작한다. `space_lm.py unwrap` 경로는 이번에 다시 돌리지 않았다.
- `web` 단계는 `EB_WEB_BASE`의 뷰어 폴더(`index.html`, `space.glb`, `lut/`, `tex/`)에서 시작한다. 공간 web export 스크립트는 아직 저장소에 없다.
- `async_denoise.py`, `space_post.py`, `lm_compress.py`는 예전 패스별 bake 경로용이며 `run_pipeline.sh`에서 쓰지 않는다.
