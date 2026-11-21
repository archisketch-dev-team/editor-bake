# Bake 결과 웹 출력 비동기화 설계 (초안)

상태: 로컬 구현(`pipeline/bake_status.py`, `run_pipeline.sh`의 `EB_WEB_ASYNC`, `EB_PREVIEW_WEB`)까지. 운영 WAS·RabbitMQ·S3 설정은 바꾸지 않았다.

로컬 실측 (11-17, `bake_space`부터 `web`까지, 가구 bake 제외):
`baking 0초 → preview_ready 0초 → baked_ready 320초 → optimized_ready 375초`. `web_opt`(55초)는 `baked_ready` 뒤에 따로 돌았다. 실패 시험(`web_opt` 설정 누락)에서는 `failed` + `web_opt rc=1`이 남았다.

## 1. 지금 순서와 시간

`run_pipeline.sh` 한 번 실행 기준 (측정값은 `logs/steps.tsv`, 2026-11-17 실행 보고서 참고).

```
furn_unwrap → repack → furn_prebake → bake_space / bake_furniture → post → denoise → png → web_glb → web_opt
```

- `web_glb` (`furn_web.py`, numpy 분할, 약 44초): 가구 GLB. `TEXCOORD_1`에 이번 bake의 Atlas UV가 들어간다.
- `web_opt` (`web_opt.py`, 약 56초): meshopt GLB, 모바일 GLB, KTX2.
- 화면에 필요한 최소 파일은 `web_glb` 결과 + Lightmap PNG다. `web_opt`는 그 뒤에 따로 돌려도 된다.

## 2. 상태

| 상태 | 조건 | 화면 |
|---|---|---|
| `queued` | 작업 등록 | 이전 결과 또는 Lightmap 없는 모델 |
| `baking` | Combined bake 진행 | 위와 같음 |
| `preview_ready` | 이전 bake의 web 결과가 있고, 그 GLB의 Atlas UV가 이번 Atlas와 같음 (`atlas_hash` 일치) | 이전 GLB + 이전 Lightmap |
| `baked_ready` | 이번 bake의 Lightmap PNG + `furniture_high.glb` 업로드, `glb_atlas_check` 통과 | 새 GLB + 새 PNG |
| `optimized_ready` | meshopt GLB, 모바일 GLB, KTX2 업로드 | 압축본으로 교체 |
| `failed` | 단계 이름 + 사유 코드 | 마지막 성공 상태 유지 |

`preview_ready`의 제약 (검증 결과):
- 가구 GLB는 tile별로 메시를 나누고 tile 안 좌표만 `TEXCOORD_1`에 넣는다 (`manifest.furniture_high.meshes[].tile`). Atlas 배치가 바뀌면 기존 GLB에 새 Lightmap을 그대로 씌울 수 없다.
- 그래서 기존 web 메시는 `atlas_hash`(가구별 Atlas 사각형 + UV2 해시)가 같을 때만 재사용한다. 다르면 `preview_ready`를 건너뛰고 `baked_ready`(새 GLB 44초)를 기다린다.
- 배치가 바뀌어도 메시를 재사용하려면 5단계(모델별 GLB + 배치 manifest의 인스턴스별 UV scale/offset)가 필요하다.

## 3. 작업 흐름 (기존 `projectExport` 구조를 따름)

기존 흐름 (이전 조사, 코드 위치는 그때 확인한 것):
WAS `projectExport` → RabbitMQ `projectExport` → consumer `MessageService.java:492` `createRenderProjectExportCommand` → `render/script/export_script.py` → `ExportBuilder` → S3 sync → `update_export_status` (1 처리중, 2 완료, 99999 실패).

제안:

```
WAS  POST bake ──> RabbitMQ bakeLightmap (GPU 작업자)
                     furn_unwrap … png, web_glb, atlas_check
                     S3 업로드 → status baked_ready
                     └─> RabbitMQ bakeWebOptimize (CPU 작업자)
                           web_opt → S3 업로드 → status optimized_ready
```

- GPU 작업자는 `web_opt`를 기다리지 않는다. GPU가 다음 bake를 바로 받는다.
- `bakeWebOptimize`는 CPU만 쓴다 (gltfpack, toktx). 같은 `bakeId`로 다시 받아도 결과가 같다 (멱등).
- 단계마다 실패를 `failed`로 알린다. 분류 안 된 예외도 마지막 안전망에서 `failed`로 보낸다 (무한 로딩 방지).

## 4. API (제안, 미구현)

| 메서드 | 경로 | 내용 |
|---|---|---|
| `POST` | `/v1/projects/{projectId}/bakes` | 작업 등록. 응답 `{bakeId, status: "queued"}` |
| `GET` | `/v1/projects/{projectId}/bakes/{bakeId}` | `{status, stage, updatedAt, files{preview,baked,optimized}, timings, error}` |
| `GET` | `/v1/projects/{projectId}/bakes/latest` | 화면이 처음 열 때 쓰는 마지막 성공 결과 |
| 내부 | 작업자 → WAS 상태 갱신 | `update_export_status`와 같은 방식, 아래 코드 사용 |

상태 코드 제안: 10 queued, 11 baking, 12 preview_ready, 13 baked_ready, 14 optimized_ready, 99999 failed. 기존 export 코드(1, 2)와 겹치지 않게 한다.

## 5. 파일 계약 (S3)

```
projects/<projectId>/bake/<bakeId>/
  manifest.json              # 마지막에 올린다 (커밋 표시). state, atlas_hash, 파일 목록, 크기, sha1
  baked/
    furniture_high.glb       # TEXCOORD_0 = 재질 UV1, TEXCOORD_1 = tile 안 Atlas UV
    space.glb, filters.glb, env.jpg
    lmc/Furniture_High_combined.<tile>.png, Space_Lightmap_combined.1001.png, Furniture_High_alpha.<tile>.png
  optimized/
    furniture_high.opt.glb   # EXT_meshopt_compression → Planner에 MeshoptDecoder 필요 (#6252)
    furniture_mobile.glb
    lmc/*.ktx2, *_m.ktx2 (2048), *_p.png (미리보기)
  report/steps.tsv, atlas_check.json, bake_timing_*.json
```

- 파일을 먼저 올리고 `manifest.json`을 마지막에 덮어쓴다. 화면은 manifest에 적힌 상태와 파일만 읽는다.
- `optimized_ready`가 되어도 `baked/`는 지우지 않는다. 메시 이름이 같아서(`-kn` 유지) 화면은 같은 이름의 메시를 교체한다.
- `atlas_hash`: 가구별 Atlas 사각형(tile, x, y, side) + 모델 캐시 키(mc4)로 만든다. 같으면 이전 `baked/`를 `preview_ready`로 쓴다.

## 6. 화면 쪽 요구

- Planner는 three 0.186.1. `TEXCOORD_1` → `uv1`, `texture.channel`, MeshoptDecoder가 필요하다. PR #6252가 머지되기 전에는 `optimized/` meshopt GLB를 Planner에서 못 연다 (develop loader: `setMeshoptDecoder must be called before loading compressed files`).
- meshopt GLB의 `TEXCOORD_1`은 gltfpack 기본 12비트(`-vtf`)로 줄어든다. 4096 Atlas 기준 차이 중앙값 0.35 texel, 최대 0.76 texel (아래 검증). `-vt 14`는 +3.0 MB에 중앙값 0.09 texel, `-vt 16`은 +5.9 MB에 0.02 texel.

## 7. 남은 결정

- `-vt` 비트 수 (현재 12 유지, 화면 비교 후 결정).
- `preview_ready`에서 `atlas_hash`를 어디에 저장할지 (manifest vs DB).
- 작업자 배치: GPU 작업자에서 `post`·`denoise`까지 할지, CPU로 넘길지 (`bake_timing` 결과 기준).
