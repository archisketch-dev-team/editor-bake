# [dev] RabbitMQ `scene-bake` 큐 생성 요청

## 요약

- **대상: dev RabbitMQ만** (`q.dev.archisketch.com`, vhost `/dev-render`). prod는 바꾸지 않습니다.
- **만들 것: 큐 1개, 연결 1개, 정책 1개**
- 용도: 에디터의 "고품질 3D 도면변환" 작업을 GPU 서버에 넘기는 대기줄입니다.

## 흐름

```text
dashboard-was ──(exchange dev-render, routing key scene-bake)──> 큐 scene-bake ──> dev GPU 워커 (L4)
```

1. 에디터에서 버튼을 누르면 dashboard-was가 메시지 1개를 보냅니다.
2. GPU 워커가 메시지를 하나씩 꺼내 베이크합니다. 한 건에 약 30~60분 걸립니다.
3. 베이크가 끝나면 워커가 ack(처리 완료)를 보냅니다.
4. KEDA가 대기 메시지 수를 보고 GPU 워커를 0대에서 켜고, 일이 없으면 다시 끕니다.

기존 `furniture-snapshot` 큐와 같은 방식입니다. 앱 코드(dashboard-was, 워커)는 큐를 직접 만들지 않습니다.

## 1. 큐

| 항목 | 값 |
|---|---|
| vhost | `/dev-render` |
| 이름 | `scene-bake` |
| 종류 | classic |
| durable | true (RabbitMQ가 재시작해도 남음) |
| auto-delete | false |
| arguments | **없음** |

arguments를 비워 두는 이유:

- `x-max-priority`: 쓰지 않습니다. 베이크 작업은 모두 같은 순위입니다.
- `x-dead-letter-exchange`: 쓰지 않습니다. `render-dlq`로 가면 재처리 과정에서 렌더가 다시 돕니다. 실패는 워커가 S3 상태 파일에 기록합니다.
- `x-message-ttl`: 쓰지 않습니다. 대기 중인 작업이 사라지면 안 됩니다.

## 2. 연결 (binding)

| 항목 | 값 |
|---|---|
| source exchange | `dev-render` (dashboard-was가 이미 쓰는 exchange) |
| destination | queue `scene-bake` |
| routing key | `scene-bake` (큐 이름과 같게) |

## 3. 정책: 처리 제한 시간 2시간

RabbitMQ는 기본으로 30분(`consumer_timeout` 1,800,000ms) 안에 ack가 오지 않으면 연결을 끊습니다. 연결이 끊기면 메시지가 다시 큐로 돌아갑니다. 베이크는 30분을 넘길 수 있어서, 이 큐에만 2시간을 주려고 합니다.

| 항목 | 값 |
|---|---|
| 이름 | `scene-bake-timeout` |
| pattern | `^scene-bake$` |
| apply-to | queues |
| definition | `{"consumer-timeout": 7200000}` |

**확인 부탁드립니다**

- RabbitMQ 버전: 큐별 `consumer-timeout` 정책은 3.12 이상에서 됩니다. 그보다 낮으면 알려 주세요. 그 경우 워커 쪽에서 다른 방법으로 처리하겠습니다.
- `/dev-render`의 기존 정책: 큐 하나에는 정책이 하나만 적용됩니다. 모든 큐(`.*`)에 걸린 정책이 있다면, 그 정책의 키도 위 definition에 함께 넣어 주세요. 그렇지 않으면 이 큐에는 그 정책이 빠집니다.

## 예시 명령

```bash
# 버전·기존 정책 확인
rabbitmqctl version
rabbitmqctl list_policies -p /dev-render

# 큐 + 연결
rabbitmqadmin -V /dev-render declare queue name=scene-bake durable=true auto_delete=false
rabbitmqadmin -V /dev-render declare binding source=dev-render destination=scene-bake \
  destination_type=queue routing_key=scene-bake

# 처리 제한 시간 2시간 (3.12 이상)
rabbitmqctl set_policy -p /dev-render --apply-to queues scene-bake-timeout '^scene-bake$' \
  '{"consumer-timeout":7200000}'

# 확인
rabbitmqctl list_queues -p /dev-render name durable arguments policy messages consumers | grep scene-bake
rabbitmqctl list_bindings -p /dev-render | grep scene-bake
```

## 4. 계정 권한

| 계정 | 필요한 권한 |
|---|---|
| dashboard-was 계정 | `dev-render` exchange에 write (지금도 쓰고 있으면 추가 작업 없음) |
| GPU 워커 계정 (`render-gpu`를 읽는 계정) | `scene-bake` 큐에 read |

## 5. 모니터링 (KEDA)

KEDA는 Prometheus의 RabbitMQ 지표로 대기 수를 읽습니다. 큐를 만든 뒤 아래 지표가 보이는지 확인 부탁드립니다.

```text
{queue="scene-bake", vhost="/dev-render"}
```

## 참고: 메시지 형식

dashboard-was가 보내는 메시지입니다. persistent(디스크 저장)로 보냅니다.

```json
{"env": "dev", "projectId": "...", "floorplanId": "...", "bakeId": "..."}
```

## 되돌리기

```bash
rabbitmqctl clear_policy -p /dev-render scene-bake-timeout
rabbitmqadmin -V /dev-render delete queue name=scene-bake   # 연결도 함께 지워짐
```

다른 큐와 exchange는 바뀌지 않습니다.
