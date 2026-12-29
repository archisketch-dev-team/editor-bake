# [dev] 고품질 3D 도면변환: 백엔드 요청 (RabbitMQ 큐)

> 대상: **dev만**. prod는 바꾸지 않습니다.
> 요청자: brown (Brown Choi) · 작성일 2026-11-19

## 한 줄 요약

dev RabbitMQ `/dev-render`에 **`scene-bake` 큐 1개**를 만들어 주세요. 만든 뒤 아래 "확인 부탁" 세 가지를 알려 주세요.

## 무엇을 하는 기능인가요

에디터에서 **고품질 3D 도면변환** 버튼을 누르면, GPU 서버가 공간 전체의 빛과 그림자를 구워(베이크) 웹 3D 뷰어를 만듭니다.

- 한 건에 **15~30분** 걸립니다. 큰 도면은 로컬 RTX 5080에서 15분 29초였습니다.
- 그래서 바로 처리하지 않고 큐에 넣어 두었다가 GPU 서버가 하나씩 꺼내 처리합니다.

## 전체 흐름

```text
에디터 버튼
  → dashboard-was  (작업 기록 + 큐에 메시지 1개)
  → RabbitMQ  /dev-render  exchange "dev-render"  → 큐 "scene-bake"
  → dev GPU 워커 (L4, KEDA가 0대 ↔ 켜기)
  → 베이크 → LOD → dev S3  projects/{projectId}/bake/{bakeId}/
  → 상태 파일 갱신 → 에디터에 "고품질 3D 보기"
```

기존 **가구 스냅샷(`furniture-snapshot`) 큐와 같은 방식**입니다. 앱 코드는 큐를 직접 만들지 않습니다.

## 만들어 주실 것

### 1. 큐

| 항목 | 값 |
|---|---|
| vhost | `/dev-render` |
| 이름 | `scene-bake` |
| 종류 | classic, durable |
| auto-delete | false |
| arguments | **없음** |

arguments를 비워 두는 이유는 아래와 같습니다.

- 우선순위(`x-max-priority`): 쓰지 않습니다. 모든 작업이 같은 순서로 처리됩니다.
- 실패 큐(`x-dead-letter-exchange`): 쓰지 않습니다. `render-dlq`로 가면 재처리 과정에서 렌더가 다시 돕니다. 실패는 워커가 S3 상태 파일에 적습니다.
- 메시지 만료(`x-message-ttl`): 쓰지 않습니다. 기다리던 작업이 사라지면 안 됩니다.

### 2. 연결 (binding)

| 항목 | 값 |
|---|---|
| exchange | `dev-render` (dashboard-was가 지금 쓰는 것) |
| 큐 | `scene-bake` |
| routing key | `scene-bake` |

### 3. 처리 제한 시간 2시간 (정책)

RabbitMQ는 기본으로 **30분** 안에 ack(처리 완료)가 오지 않으면 연결을 끊습니다. 그러면 메시지가 큐로 돌아가서 같은 베이크가 다시 돕니다. 베이크는 30분을 넘길 수 있으므로, 이 큐에만 2시간을 주려고 합니다.

| 항목 | 값 |
|---|---|
| 정책 이름 | `scene-bake-timeout` |
| pattern | `^scene-bake$` |
| apply-to | queues |
| definition | `{"consumer-timeout": 7200000}` |

## 확인 부탁

1. **RabbitMQ 버전**: 큐별 `consumer-timeout`은 3.12 이상에서 됩니다. 그보다 낮으면 알려 주세요. 워커 쪽에서 다른 방법(시작할 때 ack + S3 상태)으로 바꾸겠습니다.
2. **`/dev-render`의 기존 정책**: 큐 하나에는 정책이 하나만 걸립니다. 모든 큐(`.*`)에 걸린 정책이 있으면 그 키도 위 definition에 함께 넣어 주세요.
3. **모니터링 지표**: 큐를 만든 뒤 Prometheus에 `{queue="scene-bake", vhost="/dev-render"}`가 보이는지 알려 주세요. KEDA가 이 값으로 GPU 서버를 켜고 끕니다.

## 계정 권한

| 계정 | 필요한 권한 |
|---|---|
| dashboard-was | exchange `dev-render`에 write (지금 쓰고 있으면 추가 없음) |
| GPU 워커 (`render-gpu`를 읽는 계정) | 큐 `scene-bake`에 read |

## 참고 명령

```bash
# 확인
rabbitmqctl version
rabbitmqctl list_policies -p /dev-render

# 큐 + 연결
rabbitmqadmin -V /dev-render declare queue name=scene-bake durable=true auto_delete=false
rabbitmqadmin -V /dev-render declare binding source=dev-render destination=scene-bake \
  destination_type=queue routing_key=scene-bake

# 처리 제한 시간 2시간 (3.12 이상)
rabbitmqctl set_policy -p /dev-render --apply-to queues scene-bake-timeout '^scene-bake$' \
  '{"consumer-timeout":7200000}'

# 만든 뒤 확인
rabbitmqctl list_queues -p /dev-render name durable arguments policy messages consumers | grep scene-bake
rabbitmqctl list_bindings -p /dev-render | grep scene-bake
```

## 메시지 형식 (참고)

dashboard-was가 persistent(디스크 저장)로 보냅니다.

```json
{"env": "dev", "projectId": "...", "floorplanId": "...", "bakeId": "..."}
```

## 되돌리기

```bash
rabbitmqctl clear_policy -p /dev-render scene-bake-timeout
rabbitmqadmin -V /dev-render delete queue name=scene-bake   # 연결도 같이 지워짐
```

다른 큐와 exchange에는 영향이 없습니다.

## 결과 예시 (로컬에서 만든 dev 결과)

- 작은 도면: https://dev-resources.archisketch.com/bake/ZIILI7Q1D5BD122961348D1/20261119214246-small/index.html
- 일반 주거: https://dev-resources.archisketch.com/bake/YZxmDAU47F285EC91564B68/20261119214223-residential/index.html
- 큰 도면: https://dev-resources.archisketch.com/bake/YBvR6DDF3CF1057756C4114/20261119214235-large/index.html
