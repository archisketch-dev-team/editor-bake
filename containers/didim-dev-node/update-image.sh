#!/bin/bash
# Put a new render-package-fast develop image on the dev scene-bake node (Didim account, CloudShell).
#   bash update-image.sh <develop image tag = render-package-fast commit sha>
# Starts the node if the schedule has stopped it, swaps the container (same command as userdata.sh),
# prints the running image and stops the node again if it was stopped. Secrets stay on the node.
set -eu
TAG=${1:?usage: update-image.sh <image tag>}
REGION=ap-northeast-2
ID=$(aws ec2 describe-instances --region $REGION --filters Name=tag:Name,Values=didim-scene-bake-dev \
  Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].InstanceId' --output text)
[ -n "$ID" ] || { echo "node didim-scene-bake-dev not found"; exit 1; }
STATE=$(aws ec2 describe-instances --region $REGION --instance-ids $ID --query 'Reservations[0].Instances[0].State.Name' --output text)
echo "node $ID: $STATE"
if [ "$STATE" != running ]; then
  aws ec2 wait instance-stopped --region $REGION --instance-ids $ID 2>/dev/null || true
  aws ec2 start-instances --region $REGION --instance-ids $ID >/dev/null
  aws ec2 wait instance-running --region $REGION --instance-ids $ID
fi
for i in $(seq 1 40); do
  [ "$(aws ssm describe-instance-information --region $REGION --filters Key=InstanceIds,Values=$ID \
    --query 'InstanceInformationList[0].PingStatus' --output text)" = Online ] && break
  sleep 10
done

NODE=$(mktemp)
cat > "$NODE" <<EOF
set -eu
REGION=$REGION
REGISTRY=026141090148.dkr.ecr.ap-northeast-2.amazonaws.com
IMG=\$REGISTRY/render/dev/render-package-fast:$TAG
EOF
cat >> "$NODE" <<'EOF'
S=$(aws secretsmanager get-secret-value --region $REGION --secret-id didim-render/rabbitmq --query SecretString --output text)
f() { python3 -c 'import sys, json; print(json.loads(sys.argv[1])[sys.argv[2]])' "$S" "$1"; }
AWS_ACCESS_KEY_ID=$(f AWS_ACCESS_KEY_ID) AWS_SECRET_ACCESS_KEY=$(f AWS_SECRET_ACCESS_KEY) aws ecr get-login-password --region $REGION \
  | docker login --username AWS --password-stdin $REGISTRY >/dev/null
unset S
for i in 1 2 3; do docker pull -q "$IMG" && break; sleep 30; done
docker logout $REGISTRY >/dev/null; rm -rf /root/.docker
docker rm -f scene-bake >/dev/null 2>&1 || true
docker run -d --name scene-bake --restart unless-stopped --gpus all --shm-size 8g --network host \
  --env-file /root/scene-bake.env -v /data:/data --entrypoint /bin/bash "$IMG" -c \
  'while true; do "$SCENE_BAKE_PYTHON" "$EDITOR_BAKE_DIR/tools/scene_bake_consumer.py" --reserved-gpu || sleep 60; sleep 20; done' >/dev/null
sleep 20
docker ps --filter name=scene-bake --format '{{.Image}} | {{.Status}}'
docker logs --tail 5 scene-bake 2>&1 | sed 's/amqp:[^ ]*/amqp:***/g'
docker image prune -f >/dev/null
EOF
CMD=$(aws ssm send-command --region $REGION --instance-ids $ID --document-name AWS-RunShellScript --timeout-seconds 1800 \
  --parameters "$(python3 -c 'import json, sys; print(json.dumps({"commands": [open(sys.argv[1]).read()]}))' "$NODE")" \
  --query Command.CommandId --output text)
rm -f "$NODE"
# the pull of a new image can take several minutes (the waiter gives up after 100 s)
for i in $(seq 1 180); do
  S=$(aws ssm get-command-invocation --region $REGION --command-id $CMD --instance-id $ID --query Status --output text 2>/dev/null || echo Pending)
  case $S in Pending|InProgress|Delayed) sleep 10 ;; *) break ;; esac
done
aws ssm get-command-invocation --region $REGION --command-id $CMD --instance-id $ID --query '[Status,StandardOutputContent,StandardErrorContent]' --output text

if [ "$STATE" = stopped ] || [ "$STATE" = stopping ]; then
  aws ec2 stop-instances --region $REGION --instance-ids $ID >/dev/null
  echo "node stopped again (it was $STATE)"
fi
