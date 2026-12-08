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

## 알려진 한계

- 투명(알파) 면의 라이트맵은 Cycles와 값이 다르다. GLIM은 알파와 무관하게 면에 닿는 빛을 굽고 Cycles는 투명을 확률적으로 통과시킨다.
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
