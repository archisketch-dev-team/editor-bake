# scene-bake GPU 워커 이미지: 들어가야 할 것

## 디딤 GPU 배정

베이크 대기가 없으면 기존 렌더 배정을 그대로 쓰므로, 주간에는 8대 모두 렌더에 쓸 수 있습니다. dev 베이크가 대기하면 다음 빈 GPU 1~2대를 베이크에 먼저 배정합니다. 진행 중인 렌더는 계속 처리합니다. 베이크가 끝난 GPU는 다음 작업부터 다시 배정합니다.

| 설정 | 값 |
|---|---|
| `FARM_SCENE_BAKE_ENABLED` | 배정기에 `1`을 주면 dev 베이크 대기를 확인 |
| `BAKE_AMQP_URL` | 배정기와 베이크 가능 노드에 dev 전용 주소 주입. `/dev-render`에서 큐 대기 확인과 읽기 권한 필요 |
| `EDITOR_BAKE_DIR`, `SCENE_BAKE_PYTHON` | 설치한 editor-bake 폴더와 전용 Python 실행 파일 |
| `BAKE_ROOT`, `BAKE_BASE_ENV` | 작업 폴더와 실제 베이크 설정 파일 |
| `RENDER_REPO`, `BLENDER_BIN`, `BAKE_ENGINE_BLEND` | 렌더 코드, Blender 실행 파일, 렌더 엔진 `.blend` |

전용 Python에는 최신 `boto3`, `pika`와 기존 베이크 Python 의존성을 설치합니다. 베이크 도구를 설치한 노드가 후보가 됩니다. 배정기는 기존 렌더와 베이크의 GPU 점유를 함께 기록합니다. dev 큐를 읽을 수 없으면 렌더 배정을 계속합니다.

기존 dev 큐 `scene-bake`를 사용합니다. 메시지는 `env`, `projectId`, `floorplanId`, `bakeId`, `renderUuid`가 필요합니다. `renderUuid`는 요청 당시의 저장된 장면을 가리킵니다. 결과 상태는 dev S3의 `projects/{projectId}/bake/{bakeId}/status.json`에 저장합니다. 베이크 완료와 실패는 이 ID로 조회합니다.

## dev 이미지 빌드

Blender 5.3.0과 `scene-bake` 코드가 들어 있는 `render-package-fast` 이미지 위에 올립니다. 렌더와 베이크가 같은 SimpleBake 2.9.11 설치를 사용합니다. Parallax, Real Camera, Collada도 재사용합니다. UVPackmaster 4.1.4 Pro, gltfpack 1.3, toktx 4.4.2, Node 22, LOD Optimizer와 AgX LUT를 추가합니다.

`editor-bake` 폴더에서 실행합니다. 변수에는 이미 준비된 로컬 경로를 지정합니다. Optimizer는 기존 `develop` 체크아웃을 사용합니다. `WEB_TOOL_DIR`에는 `gltfpack`과 `ktx/`가 있어야 합니다. `LUT_DIR` 자체에 `luts.json`이 있어야 합니다.

```bash
docker buildx build --platform linux/amd64 --load \
  -f containers/dev-bake.Dockerfile \
  --build-arg "RENDER_IMAGE=$RENDER_IMAGE" \
  --build-context "optimizer=$LOD_OPTIMIZER_DIR" \
  --build-context "webtools=$WEB_TOOL_DIR" \
  --build-context "bake_luts=$LUT_DIR" \
  --build-context "uvpackmaster=$UVPACKMASTER_DIR" \
  -t scene-bake-worker:dev .
```

`UVPACKMASTER_DIR`에는 구매한 `uvpackmaster4-addon-4.1.4.zip`과 `uvpm-engine-pro-4.1.4-linux-x86_64.run`이 있어야 합니다. 엔진 설치 파일이 약 15MB라서 `--secret`(500KB 제한)은 실패합니다. 이름 붙인 빌드 컨텍스트를 bind mount로 읽기 때문에 설치 파일 자체는 이미지 층에 남지 않습니다.

설치 파일은 빌드 시에만 주입합니다. 설치된 애드온이 포함된 이미지는 사내에서 사용합니다. 빌드 중 Blender 버전, 애드온 활성화, UVPackmaster 엔진, 압축 도구와 Optimizer 실행을 검사합니다.

dev 설정은 공간·가구 35샘플, 4K 라이트맵, 시트 2장 단위 굽기를 유지합니다. Linux에서는 기존 합성을 CPU로 실행하고, 노이즈 제거 노드는 같은 서버의 GPU를 우선 사용합니다. GPU를 쓸 수 없으면 Blender가 CPU로 처리합니다. 실제 L4 시간과 화면 품질은 별도로 확인합니다.
