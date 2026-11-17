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

## 공간·가구 라이트맵 bake (로컬 작업본, 2026-11-17)

공간과 가구 전체를 흰 재질로 바꿔 Cycles Combined bake 한 번으로 조명·그림자를 굽고, three.js 뷰어에서 확인하는 파이프라인이다. 로컬 테스트 코드 그대로 올린 것이라 경로가 작업 PC 기준으로 고정돼 있다.

### 폴더

- `pipeline/`: bake 단계 스크립트와 실행용 셸 스크립트
- `qa/`: 결과 비교·검증 스크립트 (이전 결과 대비 이미지 차이, GLB 삼각형 비교, 침대 하부 probe)
- `web/index.html`: 확인용 뷰어 (`?lm=2k`, `?glb=<file>`, `?ktx=0`)
- `web/plannertest/`: Planner GLTFLoader의 `uv1`·Meshopt 확인 페이지

### 단계

| 단계 | 스크립트 | 비고 |
|---|---|---|
| 공간 unwrap/prebake | `space_all.sh` → `space_lm.py`, `space_post.py` | |
| 가구 unwrap (모델별 캐시 `mc3`) | `mc_test.sh` → `furn_lm.py unwrap` | 형상+UV1 키로 모델 단위 UV2 캐시, cold 428초 / warm 71초 |
| 아틀라스 재배치 | `lm_repack.py` | UV2 섬을 다시 펴지 않고 4096 타일에 배치, 16초 |
| bake 준비 | `furn_lm.py bake` (`LM_PREBAKE_ONLY=1`), `white_materials.py`, `normals_fix.py`, `space_repack.py` | 101초 |
| Combined bake | `combined_run.sh` → `combined_setup.py`, `orient_probe.py`, `orient_parts.py` | 방향 probe + bake 128spp + alpha, 566초 (bake 427초) |
| 빈 texel 채우기 | `combined_post.py` | push-pull, 59초 |
| denoise·PNG | `dn_png.ps1` → `gpu_dn_win.py`, `exr_to_agx_png.py` | Windows Blender |
| 웹 GLB | `furn_web.py` | numpy 재질 분리, 44초 |
| 웹 압축 | `web_opt.py`, `lm_compress.py` | meshopt + KTX2, 56초 |

`chain_mc.sh`가 재배치부터 채우기까지, `web4k2.sh`가 GLB와 압축을 이어서 실행한다.

### 외부 의존 (이 저장소에 없음)

- Blender 5.2.1 (WSL `/home/archi/blender/blender-5.2.1-linux-x64`, Windows `Blender 5.2`)
- SimpleBake, UVPackmaster 4 애드온
- `furn_lm.py`의 `policy` 모듈: render-package-fast `feat/bake-high-low` 브랜치의 `modeling/bake`
- 입력 장면(`test.blend`)과 결과물(blend, EXR, GLB, KTX2)은 용량 때문에 올리지 않았다.

### 알려진 제약

- 스크립트 안의 경로(`/mnt/c/Users/archi/.kiro/crew/scratch`, `/mnt/d/bake-20261110` 등)가 작업 PC 기준이다.
- 운영 서버·큐 연동은 없다. 비동기 GLB(`preview_ready` / `baked_ready` / `optimized_ready`)와 GPU 병렬 bake는 아직 설계 전이다.
