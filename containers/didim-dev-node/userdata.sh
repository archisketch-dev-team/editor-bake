#!/bin/bash
# dev scene-bake node on the Didim AWS account (g6.2xlarge, Didim farm AMI: docker + nvidia toolkit).
# Runs on first boot only. The container restarts by itself after the daily stop/start (unless-stopped).
# Reads two Secrets Manager entries, never prints them:
#   didim-render/rabbitmq        AWS keys of the render IAM user (ECR pull, dev bucket projects/* and modelings/*)
#   didim-render/dev-scene-bake  RabbitMQ user didim-scene-bake (/dev-render, read scene-bake only)
exec > /var/log/scene-bake-dev.log 2>&1
set -eu
REGION=ap-northeast-2
REGISTRY=026141090148.dkr.ecr.ap-northeast-2.amazonaws.com
IMG=$REGISTRY/render/dev/render-package-fast:__IMAGE_TAG__

secret() { aws secretsmanager get-secret-value --region $REGION --secret-id "$1" --query SecretString --output text; }
field() { python3 -c 'import sys, json; print(json.loads(sys.argv[1])[sys.argv[2]])' "$1" "$2"; }
S=$(secret didim-render/rabbitmq)
D=$(secret didim-render/dev-scene-bake)
AK=$(field "$S" AWS_ACCESS_KEY_ID)
SK=$(field "$S" AWS_SECRET_ACCESS_KEY)

AWS_ACCESS_KEY_ID=$AK AWS_SECRET_ACCESS_KEY=$SK aws ecr get-login-password --region $REGION \
  | docker login --username AWS --password-stdin $REGISTRY
for i in 1 2 3; do docker pull "$IMG" && break; sleep 30; done
docker logout $REGISTRY
rm -rf /root/.docker

umask 077
python3 - "$D" > /root/scene-bake.env <<'PY'
import json, sys, urllib.parse as u
d = json.loads(sys.argv[1])
q = lambda s: u.quote(s, safe='')
print('BAKE_AMQP_URL=amqp://%s:%s@%s:%s/%s' % (q(d['username']), q(d['password']), d['host'], d['port'], q(d['vhost'])))
PY
cat >> /root/scene-bake.env <<EOF
AWS_ACCESS_KEY_ID=$AK
AWS_SECRET_ACCESS_KEY=$SK
AWS_DEFAULT_REGION=$REGION
BAKE_ROOT=/data/scene-bake
ENV=development
DEPLOYMENT=dev
DEPLOY_ENV=dev
API_HOST=https://api.dev.archisketch.com
CDN_URL=https://dev-resources.archisketch.com
BUCKET_NAME=dev-archisketch-resources
RENDER_ENGINE_DEVICE=GPU
RENDER_ENGINE_CYCLE_DEVICE=OPTIX
# DevelopmentSettings requires these strings. The scene build (render_script.py, DEBUG) never connects to the
# broker; the bake consumer uses BAKE_AMQP_URL. RENDER_API_KEY only serves the parts API and error reports.
RABBITMQ_USER=unused
RABBITMQ_PASSWORD=unused
RENDER_API_KEY=
EOF
unset S D AK SK

mkdir -p /data/scene-bake
docker rm -f scene-bake 2>/dev/null || true
# One delivery per consumer run (scene_bake_consumer.py); loop so the node keeps taking work.
docker run -d --name scene-bake --restart unless-stopped --gpus all --shm-size 8g --network host \
  --env-file /root/scene-bake.env -v /data:/data --entrypoint /bin/bash "$IMG" -c \
  'while true; do "$SCENE_BAKE_PYTHON" "$EDITOR_BAKE_DIR/tools/scene_bake_consumer.py" --reserved-gpu || sleep 60; sleep 20; done'
echo SCENE_BAKE_NODE_READY
