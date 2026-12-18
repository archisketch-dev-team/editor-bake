#!/bin/bash
# Run once in the Didim account CloudShell (ap-northeast-2):  bash setup.sh <render-package-fast image tag>
# Creates: IAM role/profile didim-scene-bake-dev-node, 1 x g6.2xlarge "didim-scene-bake-dev" from the farm
# launch template (AMI, security group, 200 GB disk), and weekday 09:00-19:00 KST start/stop schedules.
# Does not touch the render farm: the farm ASG / scripts only manage instances named didim-render-gpu.
# Undo: bash setup.sh --delete
set -eu
REGION=ap-northeast-2
ACCOUNT=106002845764
NAME=didim-scene-bake-dev
ROLE=$NAME-node
SCHED_ROLE=$NAME-scheduler
HERE=$(cd "$(dirname "$0")" && pwd)

if [ "${1:-}" = --delete ]; then
  for s in $NAME-start $NAME-stop; do aws scheduler delete-schedule --region $REGION --name $s || true; done
  ids=$(aws ec2 describe-instances --region $REGION --filters Name=tag:Name,Values=$NAME \
        Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[].Instances[].InstanceId' --output text)
  [ -n "$ids" ] && aws ec2 terminate-instances --region $REGION --instance-ids $ids >/dev/null
  echo "terminated: ${ids:-none} (roles and secret kept)"
  exit 0
fi
TAG=${1:?image tag}

# 1) node role: read the two secrets, SSM for logs. Nothing else.
if ! aws iam get-role --role-name $ROLE >/dev/null 2>&1; then
  aws iam create-role --role-name $ROLE --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name $ROLE --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  aws iam create-instance-profile --instance-profile-name $ROLE >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name $ROLE --role-name $ROLE
fi
aws iam put-role-policy --role-name $ROLE --policy-name read-scene-bake-secrets --policy-document "{
  \"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"secretsmanager:GetSecretValue\",\"Resource\":[
  \"arn:aws:secretsmanager:$REGION:$ACCOUNT:secret:didim-render/rabbitmq-*\",
  \"arn:aws:secretsmanager:$REGION:$ACCOUNT:secret:didim-render/dev-scene-bake-*\"]}]}"

# 2) scheduler role: start/stop only this node (by Name tag)
if ! aws iam get-role --role-name $SCHED_ROLE >/dev/null 2>&1; then
  aws iam create-role --role-name $SCHED_ROLE --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"scheduler.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
fi
aws iam put-role-policy --role-name $SCHED_ROLE --policy-name start-stop-scene-bake-node --policy-document "{
  \"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":[\"ec2:StartInstances\",\"ec2:StopInstances\"],
  \"Resource\":\"arn:aws:ec2:$REGION:$ACCOUNT:instance/*\",\"Condition\":{\"StringEquals\":{\"aws:ResourceTag/Name\":\"$NAME\"}}}]}"
sleep 10   # new instance profiles take a few seconds to be usable

# 3) the node (farm launch template, own name / role / user data)
ID=$(aws ec2 describe-instances --region $REGION --filters Name=tag:Name,Values=$NAME \
     Name=instance-state-name,Values=pending,running,stopping,stopped --query 'Reservations[0].Instances[0].InstanceId' --output text)
if [ "$ID" = None ] || [ -z "$ID" ]; then
  sed "s/__IMAGE_TAG__/$TAG/" "$HERE/userdata.sh" > /tmp/$NAME-ud.sh
  for try in 1 2 3; do
    ID=$(aws ec2 run-instances --region $REGION --launch-template LaunchTemplateName=didim-render-gpu,Version=3 \
      --iam-instance-profile Name=$ROLE --user-data file:///tmp/$NAME-ud.sh \
      --instance-initiated-shutdown-behavior stop \
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=purpose,Value=dev-scene-bake}]" \
      --query 'Instances[0].InstanceId' --output text) && break
    sleep 15
  done
fi
echo "INSTANCE=$ID"

# 4) weekdays 09:00 start, 19:00 stop (Asia/Seoul)
for pair in "start:cron(0 9 ? * MON-FRI *):startInstances" "stop:cron(0 19 ? * MON-FRI *):stopInstances"; do
  IFS=: read -r kind expr api <<< "$pair"
  aws scheduler delete-schedule --region $REGION --name $NAME-$kind >/dev/null 2>&1 || true
  aws scheduler create-schedule --region $REGION --name $NAME-$kind --schedule-expression "$expr" \
    --schedule-expression-timezone Asia/Seoul --flexible-time-window Mode=OFF \
    --target "{\"Arn\":\"arn:aws:scheduler:::aws-sdk:ec2:$api\",\"RoleArn\":\"arn:aws:iam::$ACCOUNT:role/$SCHED_ROLE\",\"Input\":\"{\\\"InstanceIds\\\":[\\\"$ID\\\"]}\"}" >/dev/null
  echo "SCHEDULE $NAME-$kind $expr"
done
