# GLIM 굽기 엔진 (EB_BAKE_ENGINE=glim)

공간·가구 라이트맵을 Cycles 대신 GPU 라이트맵퍼 [GLIM](https://github.com/z3y/glim)(MIT, `engines/glim/UPSTREAM`의 커밋)으로 굽는다.
Vulkan ray query로 한 번에 모든 타일을 굽고, 노이즈 제거(OIDN RTLightmap)와 이음매 보정까지 GPU/CPU에서 끝낸다.
Cycles는 굽기 전 준비(면 방향, 열린 시트 표시, 불투명도 시트)만 맡는다.

## 흐름

```
(기존) space_unwrap ... furn_prebake
glim_probe   (엔진이 GLIM으로 정해진 뒤, 웹 모델 만들기 전) engines/glim/selftest 를 구워 GPU(Vulkan ray query)와 OIDN을 확인 (2초). 안 되면 여기서 바로 실패
glim_setup   Cycles 준비만(LM_SKIP_COMBINED): 안팎 뒤집힌 면 바로잡기, 열린 시트(lm_sheet) 표시, 불투명도 시트 굽기
glim_export  pipeline/glim_export.py (Blender): 공간·가구 한 장면 + 조명 + 하늘 + 방출 + 알파 -> scene.json, meshes.bin
glim_bake    pipeline/glim_run.py: glim-bake 실행, 결과를 raw/<Space_Lightmap|Furniture_High>_combined.<타일>.exr 로 옮김
post         (기존) 앞뒷면 중 밝은 쪽을 고르고 빈 텍셀 채우기. EXR 알파 = 구워진 텍셀
denoise      GLIM이 이미 노이즈를 지웠으면 그대로 복사 (EB_GLIM_DENOISE=0 이면 기존 노이즈 제거)
(기존) png, web ...
```

공간과 가구는 한 번에 굽는다. GLIM의 반사광은 맞은 곳의 라이트맵을 읽기 때문에 나눠 구우면 다른 쪽 반사광이 빠진다.
가구가 `EB_PAGE_HEAVY_FACES`(기본 800만 면)보다 크면 기존 Cycles 쪽 굽기를 그대로 쓴다.

## 설정

| 변수 | 기본 | 뜻 |
|---|---|---|
| `EB_BAKE_ENGINE` | `cycles` | `glim` 이면 GLIM. 설정 파일이 아니라 워커 매니페스트(dev-k8s의 `scene-bake-l4-dev`)의 환경 변수로 켠다. 운영 워커는 같은 이미지·같은 `dev-worker.env`를 쓰므로 파일에 두면 다음 릴리즈에 운영도 바뀐다 |
| `EB_GLIM_BIN` | (필수) | `glim-bake` 실행 파일 (이미지에서는 `/opt/glim/bin/glim-bake`) |
| `EB_GLIM_SPACE_PX`, `EB_GLIM_FURN_PX` | `EB_TILE_PX` | 공간·가구 시트 한 장의 크기. UV 배치는 4096 기준이라 2048이면 텍셀이 2배 커진다 |
| `EB_GLIM_SAMPLES` | 32 | 직접광·방출·반사광 표본 수 |
| `EB_GLIM_CLAMP` | 25 | 반사광 표본 한도. 운영 Cycles `clamp_indirect=10`과 같은 밝기 (아래) |
| `EB_GLIM_EXPORT_FAST` | 1 | 0이면 glim_export 의 발광 삼각형 그리기를 예전 구현(삼각형마다 반복)으로 되돌린다. 결과는 바이트 단위로 같다(pipeline/glim_raster.py) |
| `EB_GLIM_EXPORT` | cache | 메시 처리를 Blender 밖 `pipeline/glim_build.py` 로 돌린다. `blender` 이면 예전처럼 Blender 안에서 모두 처리한다. 결과는 바이트 단위로 같다 |
| `EB_GLIM_DENOISE` | 1 | GLIM 안에서 OIDN RTLightmap. 0이면 노이즈를 그대로 두고 기존 `EB_DENOISE_FILTER`가 처리 |
| `EB_GLIM_WHITE_GAIN` | 0.962 | 운영 흰 재질(거칠기 0.5 Principled)이 람베르트보다 어두운 만큼 |
| `EB_GLIM_WORLD_PANO` | 2048 | 하늘을 큐브맵으로 만들 때 파노라마 가로 픽셀 |
| `EB_GLIM_ISLAND_SMOOTH` | 0 | 섬 안 매끄럽게(기존 `EB_ISLAND_SMOOTH` 값). GLIM은 이미 노이즈를 지우므로 기본 끔 |

## Cycles와 밝기를 맞춘 것 (eb-uv25, 공간 5 + 가구 8 타일, 운영 raw 35샘플과 견줌)

- 태양은 원반만 방향광으로 떼고 나머지는 하늘 큐브에 남긴다(태양 노드가 하늘 전체도 밝힌다). 하늘 표본의 10 자르기는 없앴다.
- 흰 재질 보정 0.962, 간접광 한도 25(GLIM은 맞은 곳 빛의 합을 한 번에 자르므로 Cycles의 표본별 10보다 큰 값이 같은 밝기).
- 방출 재질(Emission Color·Strength)은 라이트맵 UV로 그려 GLIM이 자기 방출로 더한다(운영은 emit 패스까지 굽는다).
- 열린 시트(커튼·블라인드)는 Cycles와 같이 뒤집은 복사본을 `FLIP_GAP`(0.002) 뒤에 두고 UV를 3행 올려(타일 +30) 굽는다. `post`가 밝은 쪽을 고른다.
- 결과: 13장 평균이 운영 raw의 약 1.0~1.02배. 가구 F1005·F1008(방출 많은 어두운 타일)은 10~20% 밝다.

## 속도 (RTX 5090, 같은 장면 13장 4096)

| | 시간 |
|---|---|
| Cycles 35샘플(OptiX) | 130초 |
| GLIM 32샘플 + 이음매 보정 | 약 24초 |
| GLIM 32샘플 + 노이즈 제거 + 이음매 보정 | 약 30초 |

해상도를 2048로 낮추면 약 12초. 공간은 4096과 같은 품질이고(기준 대비 밝기 차이 중앙값 0.01스톱 이하), 가구는 얇은 부품에서
차이가 난다(기준과 0.5스톱 넘게 다른 텍셀 15~21%, 4096은 0.5~5%).

## 알파(유리·커튼·잘라내기)

라이트맵에는 알파를 굽지 않는다. 알파는 재질이 원래 가진 알파 맵·값을 그대로 쓴다.

- 뷰어: 라이트맵(빛)을 색에 곱한 뒤 재질의 알파(`uAlphaTex` x `uAlpha`, 또는 불투명도 시트)로 섞는다.
- GLIM 굽기: 같은 알파(`furn_web.alpha_product`와 같은 길: 값, 이미지의 알파나 한 채널, 상수 곱, 1인 색 속성 곱)로
  그림자 광선을 1-알파만큼 통과시킨다. 웹이 재질에서 알파를 못 읽어 불투명도 시트를 굽는 재질은 그 시트를 라이트맵 UV로 읽는다(`--alpha-sheet`).
- 예전 Cycles 굽기는 알파 면의 라이트맵에 알파가 곱해져 있었다(흰 Principled에 Alpha = AP라 투명한 몫이 0으로 구워짐).
  eb-uv25에서 Cycles/GLIM 비가 텍셀 알파와 같았다(알파 0.098 -> 0.099, 0.063 -> 0.064, 0.333 -> 0.357). 뷰어가 알파를 한 번 더 곱하므로
  얇은 커튼·유리는 알파의 제곱만큼 어두웠다. GLIM은 이 이중 적용이 없어 그런 면이 예전보다 밝게 보인다.

## 샘플 수 (eb-uv25 2048, RTX 5090, 노이즈 제거 + 이음매 보정, 1024샘플 결과와 견줌)

| 샘플 | 굽기 | 공간 RMSE | 가구 RMSE | 가구 0.25스톱 넘게 다른 텍셀 |
|---|---|---|---|---|
| 4 | 12.5초 | 5.4% | 17.1% | 12.2% |
| 8 | 13.5초 | 4.0% | 13.2% | 9.2% |
| 16 | 13.8초 | 3.2% | 10.7% | 7.1% |
| 32 | 14.1초 | 2.8% | 9.0% | 5.7% |

굽기 시간 대부분은 샘플과 무관한 고정 비용이라 샘플을 줄여도 거의 빨라지지 않는다. 32를 기본으로 둔다.

## 알려진 한계

- 면 방향 맞추기(`orient_probe`)와 불투명도 시트는 아직 Cycles(GPU)다.
- 내보내기는 큰 장면에서 메모리를 많이 쓴다(370만 면 장면 약 11GB). 재질별 UV는 필요할 때만 읽는다. 작업 pod 메모리 한도를 넘지 않는지 확인한다.
- Vulkan ray query가 있는 GPU(RTX 계열, L4 포함)와 NVIDIA 드라이버의 그래픽 기능이 필요하다. 없으면 `glim_probe`에서 실패한다.

## 직접 돌려 보기

```bash
(cd engines/glim/cli && cargo build --release)         # slangc(Slang 2026.23.1)와 libOpenImageDenoise.so.2(OIDN 2.5.1)가 필요
engines/glim/cli/target/release/glim-bake engines/glim/selftest /tmp/glim_out    # 점검용 장면
EB_BAKE_ENGINE=glim EB_GLIM_BIN=$PWD/engines/glim/cli/target/release/glim-bake ./run_pipeline.sh --config config/local.env --from bake_space --to denoise
```

GLIM 소스는 `engines/glim/upstream`(MIT, 원본 라이선스는 `LICENSE.md`)이고 editor-bake용 수정은 다음과 같다: 텍셀 래스터화 병렬화,
결과 읽기 메모리, 이음매 풀기 속도, 하늘 자르기 제거, 간접광 한도, 방출 더하기, EXR 알파 = 덮인 텍셀, 면광원 `smooth`.

## post · png 를 Blender 없이

GLIM 경로의 `post`(`pipeline/combined_post.py`)와 `png`(`pipeline/exr_to_agx_png.py`)는 EXR 읽기·쓰기와 AgX 변환만 Blender에 맡겼으므로, Blender 폴더에 든 파이썬(`<blender>/5.3/python/bin/python3.*`: numpy, OpenEXR, OpenImageIO, PyOpenColorIO)으로 Blender를 띄우지 않고 돌린다.
- 되돌리기: `EB_POST_BLENDER=1`(예전 `blender -b` 실행). 그 파이썬이 없거나 모듈이 없으면 자동으로 Blender를 쓴다. `EB_POST_PYTHON`으로 파이썬을 지정하고, `EB_POST_PAR`(기본 6)로 동시에 도는 개수를 정한다. Cycles 경로는 바뀌지 않는다.
- `post` 결과 EXR은 예전과 같이 sRGB 인코딩된 float32 RGB이고 헤더 `colorInteropID=srgb_rec709_display`가 있다(Blender의 `image.new` 이미지가 그렇게 저장했다). `png`는 이 헤더를 보고 선형으로 되돌린 뒤 `AgX - High Contrast` / AgX / sRGB를 Blender의 `config.ocio`로 적용한다.
- 같은 입력(eb-uv25 GLIM 결과 13장) 비교: EXR 최대 절대 오차 0(값 0개 다름), PNG 최대 오차 1/255, 1 초과 차이 0개, 다른 값 비율 1.6e-6.
- Blender 없는 경로에서는 공간 시트도 시트마다 프로세스를 따로 쓰므로 통계 파일이 `Space_Lightmap_combined_post_stats_<타일>.json`으로 나뉜다. PNG 압축은 zlib 6(Blender와 크기 약 1.5% 차이).

## 공간 UV 여러 장 패킹 (LM_SPACE_PACKER=glim)

공간 UV(`pipeline/space_lm.py unwrap`)의 UDIM 8장(벽·천장 5장 + 바닥 3장) 패킹을 UVPackmaster `pack.tiles` 대신 GLIM 패커로 한다.
기본은 `uvpm`(예전 경로). `LM_SPACE_PACKER=glim` 이면 UVPackmaster 애드온을 불러오지 않는다. 되돌리기: 변수를 지운다.

- 방식: 폭 N장 x 높이 1장 캔버스 하나에 섬을 넣는다. 패커가 모든 섬에 같은 배율을 곱해 가장 크게 들어가는 배율을 찾으므로 UVPackmaster 가 N장에 맞추는 것과 같은 문제다.
  라이브러리에 `uvpacker_set_tile_width(tile_px, inset)` 를 더해 타일 경계 열과 타일 가장자리를 막아 섬이 타일에 걸치지 않게 했다(0 = 끔, 기존 호출은 그대로).
- 구현: `pipeline/glim_tile_pack.py`(bpy 없음, numpy+ctypes), 라이브러리 경로 `EB_GLIM_PACK_LIB`(기본 `/opt/glim/lib/libglim_pack.so`). 90도 회전만 쓴다(UVPackmaster 는 45도 단위).
- 여백: `LM_SPACE_GAP_PX`(기본 `LM_PAD_PX-4`=12, 섬 사이), `LM_SPACE_EDGE_PX`(기본 `LM_PAD_PX/2`=8, 타일 가장자리). UVPackmaster pixel_margin 16 이 같은 래스터 검사로 섬 사이 13px, 가장자리 8px 이다.
- 라이브러리가 없거나 배치가 안 나오면 오류로 멈춘다(조용히 UVPackmaster 로 바꾸지 않는다).
- 시험: `tests/test_glim_tile_pack.py`(라이브러리가 빌드돼 있을 때). `run_pipeline.sh` 의 space_unwrap 캐시 키는 glim 일 때만 패커 설정이 들어가 기본 키는 그대로다.
- render-package-fast 업로드 파이프라인(modeling/bake/uvs.py)의 UVPackmaster 는 이 저장소 밖이라 다루지 않았다.
