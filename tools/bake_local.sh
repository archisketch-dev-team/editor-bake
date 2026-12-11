#!/usr/bin/env bash
# Debug: bake a project on this PC and test the viewer locally, like the dev editor modal (web + phone).
#
# Usage: tools/bake_local.sh <project URL or projectId> [renderUuid] [--env prod|dev] [--port 18780] [--quote file.pdf]
#        tools/bake_local.sh --serve <project URL or projectId> [--env ...] [--port ...] [--quote ...]
#   project   e.g. https://my.archisketch.com/ko/projects/1p-kTB62TB6DyX4-mV4jFA (prod, the default)
#             or https://dev-my.archisketch.com/ko/projects/<id> (dev is picked from the host)
#   renderUuid  a finished render shot of the project (default: the newest one)
#   --serve   skip the bake; serve the last local result of this project again
#   --quote   a PDF shown by 견적 보기 (the local page has no editor to make one)
#
# Read only: tools/bake_project.sh with BAKE_PUBLISH=0. The render engine runs in DEBUG mode (uploads
# nothing) and nothing is written to S3 or to the project. The result stays in
# $BAKE_ROOT/runs/<env>-<projectId>/web. Needs this PC's bake setup (RENDER_REPO, GPU, base.env).
#
# The page is served on 127.0.0.1 only, so a real phone cannot open it. For a phone, upload with
# tools/bake_project.sh <env> <projectId> (dev bucket, QR in the viewer).
set -Eeuo pipefail
EB="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${BAKE_ROOT:-/home/archi/bake-runs/scene-bake-dev}"
export RENDER_REPO="${RENDER_REPO:-/home/archi/workspace/render-package-fast-b53}"
SERVE_ONLY=0 ENV_NAME= PORT=18780 QUOTE= ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --serve) SERVE_ONLY=1 ;;
    --env) ENV_NAME="${2:?}"; shift ;;
    --port) PORT="${2:?}"; shift ;;
    --quote) QUOTE="${2:?}"; shift ;;
    -h|--help) sed -n 2,17p "$0"; exit 0 ;;
    *) ARGS+=("$1") ;;
  esac
  shift
done
[ ${#ARGS[@]} -ge 1 ] || { sed -n 2,17p "$0"; exit 64; }
SRC="${ARGS[0]}" UUID="${ARGS[1]:-}"
# projectId from a project URL (.../projects/<id>[/...][?...]) or the id itself
PROJECT=$(sed -E 's|^.*/projects/([^/?#]+).*$|\1|' <<< "$SRC")
[[ "$PROJECT" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || { echo "projectId not found in: $SRC" >&2; exit 64; }
if [ -z "$ENV_NAME" ]; then
  case "$SRC" in *dev-my.archisketch.com*|*dev-planner.archisketch.com*) ENV_NAME=dev ;; *) ENV_NAME=prod ;; esac
fi
[[ "$ENV_NAME" =~ ^(dev|prod)$ ]] || { echo "--env must be dev or prod" >&2; exit 64; }
[[ "$PORT" =~ ^[0-9]{4,5}$ ]] || { echo "invalid --port" >&2; exit 64; }
NAME="local-$ENV_NAME-$PROJECT"
WEB="$ROOT/runs/$NAME/web"

if [ "$SERVE_ONLY" = 0 ]; then
  echo "bake $ENV_NAME project $PROJECT on this PC (read only), log: $ROOT/runs/$NAME.*"
  BAKE_PUBLISH=0 "$EB/tools/bake_project.sh" "$ENV_NAME" "$PROJECT" "$UUID" "$NAME"
fi
[ -f "$WEB/manifest.json" ] || { echo "no local result: $WEB (run without --serve first)" >&2; exit 1; }

# Same paths as S3 (projects/<id>/bake/<bakeId>/), so the viewer reads the project id the same way.
# index.html is the current web/index.html of this checkout: viewer edits show on reload.
SITE="$ROOT/local-site/$NAME"
BAKE="$SITE/projects/$PROJECT/bake/local"
rm -rf "$SITE"
mkdir -p "$BAKE"
for f in "$WEB"/*; do [ "$(basename "$f")" = index.html ] || ln -s "$f" "$BAKE/"; done
ln -s "$EB/web/index.html" "$BAKE/index.html"
ln -s "$EB/tools/local_host.html" "$SITE/index.html"
if [ -n "$QUOTE" ]; then
  [ -f "$QUOTE" ] || { echo "--quote file not found: $QUOTE" >&2; exit 64; }
  mkdir -p "$SITE/estimates/$PROJECT/1"
  cp "$QUOTE" "$SITE/estimates/$PROJECT/1/estimate.pdf"
fi

URL="http://127.0.0.1:$PORT/?project=$PROJECT"
echo
echo "테스트 화면: $URL"
echo "  웹 모달 / 모바일(390x844) / 단독 보기를 위 버튼으로 바꿔 봅니다."
echo "  폰 화면을 더 정확히: Chrome DevTools > 기기 모드(Ctrl+Shift+M)로 '단독 보기'를 여세요."
echo "  끄기: Ctrl+C. 다시 켜기: tools/bake_local.sh --serve $PROJECT --env $ENV_NAME"
exec python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$SITE"
