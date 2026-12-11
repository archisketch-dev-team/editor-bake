#!/usr/bin/env bash
# One project: scene -> catalog LOD cache -> bake -> scene LOD -> S3 viewer.
#
# Usage: tools/bake_project.sh <dev|prod> <projectId> [renderUuid] [name]
#   dev | prod   where the project lives. A manual prod run is read only (public project API + the render engine
#                in DEBUG mode, which uploads nothing) and its result goes to the DEV bucket. A queued run
#                (BAKE_JOB_ID set, started by tools/scene_bake_consumer.py) writes to the bucket of its own env.
#   renderUuid   a finished render shot of the project (default: the newest one); the render engine builds
#                the scene from it, so it is the floorplan state of that shot
#   name         run folder name (default <env>-<projectId>)
#
# Env: BAKE_BASE_ENV  pipeline settings (default $BAKE_ROOT/base.env, the stage-1 quality settings)
#      BAKE_PUBLISH   0 = stop after the bake: nothing goes to S3, the result stays in $BAKE_ROOT/runs/<name>/web
#                     (tools/bake_local.sh serves it on this PC)
#      BAKE_ROOT      work folder (default /home/archi/bake-runs/scene-bake-dev)
#      RENDER_RUNNER  render engine runner (default /home/archi/workspace/render_blender_ab.sh)
#      RENDER_REPO    render-package-fast checkout with Blender 5.3 support (required)
#      AWS_PROFILE    profile that can write the dev bucket (default: default)
#      EB_LOD_TOOL    glb-lod-optimizer checkout (same default as run_pipeline.sh)
#      BAKE_JOB_ID / BAKE_EXPECTED_FLOORPLAN  fixed result and source IDs for queued jobs
#      BAKE_API_HOST / BAKE_CDN_URL / BAKE_BUCKET  override the env defaults below
#      BAKE_ALLOWED_ENTERPRISES  comma list of enterprises a queued job may come from (default 421B6D0E746C4E6D)
# Output: $BAKE_ROOT/runs/<name>/ (logs/steps.tsv = seconds per stage, publish.json = viewer URL,
#         skipped_models.json = products left out of the bake, [{name, reason}]),
#         $BAKE_ROOT/projects.tsv (one line per run)
set -Eeuo pipefail
[ $# -ge 2 ] || { sed -n 2,22p "$0"; exit 64; }
# A failed step's own log stays in the work folder, which the queue worker empties after the job.
# Print its end to stderr so the reason reaches the pod log; the last stderr line becomes the status detail.
show_log_tail() {
  [ -f "$1" ] || return 0
  echo "---- last lines of $(basename "$1") ----" >&2
  tail -n 80 "$1" | cut -c1-500 >&2
  echo "---- end of $(basename "$1") ----" >&2
}
ENV_NAME="$1"; PROJECT="$2"; UUID="${3:-}"
case "$ENV_NAME" in
  dev)  API=https://dev-api.archisketch.com CDN=https://dev-resources.archisketch.com BUCKET=dev-archisketch-resources
        RENDER_ENV=development ;;
  prod) API=https://api.archisketch.com CDN=https://resources.archisketch.com BUCKET=archisketch-resources
        RENDER_ENV=production ;;
  *) echo "env must be dev or prod" >&2; exit 64 ;; esac
API="${BAKE_API_HOST:-$API}"; CDN="${BAKE_CDN_URL:-$CDN}"; BUCKET="${BAKE_BUCKET:-$BUCKET}"
[[ "$PROJECT" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || { echo "invalid projectId" >&2; exit 64; }
[ -z "$UUID" ] || [[ "$UUID" =~ ^[A-Za-z0-9-]{8,64}$ ]] || { echo "invalid renderUuid" >&2; exit 64; }
NAME="${4:-$ENV_NAME-$PROJECT}"
[[ "$NAME" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || { echo "invalid name" >&2; exit 64; }
# WRITE: this run may write product LODs to the env's bucket. Manual prod runs stay read only.
WRITE=0
if [ -n "${BAKE_JOB_ID:-}" ]; then
  [[ -n "$UUID" && -n "${BAKE_EXPECTED_FLOORPLAN:-}" && "$BAKE_JOB_ID" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || {
    echo "queued bakes require bakeId, sourceId and floorplanId" >&2; exit 64;
  }
  WRITE=1
elif [ "$ENV_NAME" = dev ]; then
  WRITE=1
fi
EB="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="${BAKE_ROOT:-/home/archi/bake-runs/scene-bake-dev}"
BASE_ENV="${BAKE_BASE_ENV:-$ROOT/base.env}"
RUNNER="${RENDER_RUNNER:-/home/archi/workspace/render_blender_ab.sh}"
: "${RENDER_REPO:?set RENDER_REPO to a render-package-fast checkout with Blender 5.3 (common/setting/local.py present)}"
if [ -z "${BAKE_JOB_ID:-}" ]; then export AWS_PROFILE="${AWS_PROFILE:-default}"; fi
RUN="$ROOT/runs/$NAME"
mkdir -p "$ROOT/runs" "$ROOT/scenes"
if [ -n "${BAKE_JOB_ID:-}" ]; then
  mkdir -p "$RUN"
  export BAKE_PROGRESS_FILE="$RUN/progress.jsonl"
fi
# Products left out of the bake; the queue consumer reports them as warnings. Both the scene build
# (render-package-fast: a model path it may not load) and the pipeline (pipeline/furn_lm.py) add to it.
export EB_SKIPPED_MODELS="$RUN/skipped_models.json"
t0=$(date +%s)

# 1) Load the request-specific scene input, or the render version for older requests.
SCENE_INPUT_PREFIX=
if [ -n "${BAKE_JOB_ID:-}" ] && [ -n "${BAKE_SOURCE_ENTERPRISE:-}" ]; then
  FLOORPLAN="$BAKE_EXPECTED_FLOORPLAN"
  [[ "$FLOORPLAN" =~ ^[A-Za-z0-9_-]{1,64}$ ]] || { echo "invalid floorplanId" >&2; exit 64; }
  allowed=",${BAKE_ALLOWED_ENTERPRISES:-421B6D0E746C4E6D},"
  [[ "${allowed//[[:space:]]/}" == *",$BAKE_SOURCE_ENTERPRISE,"* ]] || {
    echo "scene bake is not enabled for this enterprise" >&2; exit 66;
  }
  [ -n "${BAKE_ENGINE_BLEND:-}" ] || { echo "missing scene export engine" >&2; exit 126; }
  SCENE_INPUT_PREFIX="projects/$PROJECT/bake/inputs/$FLOORPLAN/$UUID/"
else
ids=$(python3 - "$API" "$PROJECT" "$UUID" <<'PY'
import json, os, sys, urllib.request
api, pid, uuid = sys.argv[1:4]
def get(path):
    with urllib.request.urlopen(f'{api}/v1{path}', timeout=60) as r:
        return json.load(r)
expected_floorplan = os.environ.get('BAKE_EXPECTED_FLOORPLAN')
if expected_floorplan:
    shot = get(f'/image/byUuid/{uuid}').get('image') or {}
    if (shot.get('uuid') != uuid or shot.get('projectId') != pid
            or shot.get('floorplanId') != expected_floorplan or shot.get('status') != 2):
        print('queued render shot does not match the completed project version', file=sys.stderr)
        sys.exit(65)
    # Second gate next to the WAS one (scene-bake.allowed-enterprise-ids): a queued job from an
    # enterprise that is not open for baking never starts a GPU, even if the WAS gate is missing.
    allowed = {e.strip() for e in os.environ.get('BAKE_ALLOWED_ENTERPRISES', '421B6D0E746C4E6D').split(',') if e.strip()}
    if shot.get('enterpriseId') not in allowed:
        print('scene bake is not enabled for this enterprise', file=sys.stderr)
        sys.exit(66)
else:
    shots = get(f'/public/projects/{pid}/renderings?limit=20')
    shots = shots if isinstance(shots, list) else (shots.get('renderings') or shots.get('images') or [])
    shot = next((s for s in shots if not uuid or s.get('uuid') == uuid), None)
if shot is None:
    sys.exit(f'no finished render shot{" " + uuid if uuid else ""} in project {pid}')
fid = shot.get('floorplanId')
if not fid:
    fps = (get(f'/public/projects/{pid}/detail').get('project') or {}).get('floorplans') or []
    fid = fps[0].get('id') if fps else None
if not fid:
    sys.exit('no floorplan id')
print(shot['uuid'], fid, shot.get('enterpriseId') or '-')
PY
)
read -r UUID FLOORPLAN SHOT_ENTERPRISE <<< "$ids"
fi
if [ -n "${BAKE_EXPECTED_FLOORPLAN:-}" ] && [ "$FLOORPLAN" != "$BAKE_EXPECTED_FLOORPLAN" ]; then
  echo "render shot belongs to a different floorplan" >&2; exit 65
fi
SCENE="$ROOT/scenes/$NAME-$UUID.blend"
PRODUCT_SOURCES="$ROOT/scenes/$NAME-$UUID.products.json"
echo "project $PROJECT ($ENV_NAME) shot $UUID floorplan $FLOORPLAN"

# 2) scene blend with the render engine (DEBUG: renders locally, uploads nothing)
if [ ! -f "$SCENE" ] || { [ "$WRITE" = 1 ] && [ ! -f "$PRODUCT_SOURCES" ]; }; then
  source_file=
  if [ "$WRITE" = 1 ]; then source_file="$PRODUCT_SOURCES.pending.$$"; fi
  if [ -n "${BAKE_JOB_ID:-}" ] && [ -n "${BAKE_ENGINE_BLEND:-}" ]; then
    data_dir="$ROOT/runs/$NAME.scene-data"
    mkdir -p "$data_dir"
    (
      cd "$RENDER_REPO"
      # ENABLE_CULLING=false: the render camera's view must not decide the furniture. A render shot keeps only
      # what its camera sees (prod 1p-kTB62TB6DyX4-mV4jFA: 691 items -> 53 in view), a bake needs every room.
      ENV=$RENDER_ENV DEPLOYMENT=$ENV_NAME DEBUG=true ENABLE_CULLING=false DATA_DIR="$data_dir" \
        API_HOST="$API" CDN_URL="$CDN" BUCKET_NAME="$BUCKET" \
        BAKE_PRODUCT_LOD_SOURCES="$source_file" SCENE_BAKE_OUTPUT="$data_dir/space.blend" \
        SCENE_BAKE_INPUT_PREFIX="$SCENE_INPUT_PREFIX" \
        "${BLENDER_BIN:?set BLENDER_BIN for queued bakes}" --background --python-exit-code 1 \
        "$BAKE_ENGINE_BLEND" --python render/script/render_script.py -- \
        "--uuid=$UUID" "--projectId=$PROJECT" "--env=$ENV_NAME"
    ) > "$ROOT/runs/$NAME.scene.log" 2>&1 || {
      rc=$?; show_log_tail "$ROOT/runs/$NAME.scene.log"; echo "scene build failed (exit $rc)" >&2; exit 1;
    }
  else
  data_dir=$(python3 - "$RENDER_REPO/common/setting/local.py" <<'PY'
import re, sys
m = re.search(r'^\s*DATA_DIR: ClassVar\[str\] = "([^"]+)"', open(sys.argv[1]).read(), re.M)
print(m.group(1) if m else '')
PY
)
  [ -n "$data_dir" ] || { echo "DATA_DIR not found in $RENDER_REPO/common/setting/local.py" >&2; exit 1; }
  rm -f "$data_dir/space.blend"
  RUN_ENABLE_CULLING=0 RUN_BLENDER_VERSION=5.3.0 RUN_REPO_ROOT="$RENDER_REPO" DATA_DIR="$data_dir" BAKE_PRODUCT_LOD_SOURCES="$source_file" \
    "$RUNNER" "$UUID" "$PROJECT" "$ENV_NAME" > "$ROOT/runs/$NAME.scene.log" 2>&1 || {
      rc=$?; show_log_tail "$ROOT/runs/$NAME.scene.log"; echo "scene build failed (exit $rc)" >&2; exit 1;
    }
  fi
  [ -f "$data_dir/space.blend" ] || {
    show_log_tail "$ROOT/runs/$NAME.scene.log"; echo "scene not created, see $ROOT/runs/$NAME.scene.log" >&2; exit 1;
  }
  if [ -n "$source_file" ]; then
    [ -f "$source_file" ] || { echo "product sources not collected; use the updated render checkout" >&2; exit 1; }
    mv "$source_file" "$PRODUCT_SOURCES"
  fi
  mv "$data_dir/space.blend" "$SCENE"
  # Whether the render engine restored the CPU furniture snapshot (restored / missing / unusable) and how long it took.
  grep -m1 -E 'Furniture Snapshot' "$ROOT/runs/$NAME.scene.log" | cut -c1-200 || true
fi
t_scene=$(( $(date +%s) - t0 ))
echo "scene ${t_scene}s"

# Blender of the pipeline settings (the bake uses the same one). The product LOD step needs it to unwrap
# TEXCOORD_1 for catalog models that have none; it reads EB_BLENDER from the environment, not from BASE_ENV.
eb_blender=$(sed -n 's/^EB_BLENDER=//p' "$BASE_ENV" | tail -1)

# Cache registered product assets separately from scene-specific lightmaps. A manual prod run stays read only.
t_lod0=$(date +%s)
if [ "$WRITE" = 1 ]; then
  lod_args=()
  if [ "$ENV_NAME" = prod ]; then lod_args=(--allow-prod-write); fi   # only queued prod jobs get here
  # The bake only reuses product LODs; the LOD server (render-package-fast product_lod_worker.py) makes the missing ones
  # in the background. Making them here held a dev bake 16 minutes for one model (2026-12-11).
  # BAKE_PRODUCT_LOD_BUILD=1: make them here as before.
  if [ "${BAKE_PRODUCT_LOD_BUILD:-0}" != 1 ]; then lod_args+=(--check-only); fi
  EB_BLENDER="${EB_BLENDER:-${eb_blender:-${BLENDER_BIN:-}}}" \
    python3 "$EB/pipeline/product_lod_s3.py" "$ENV_NAME" "$PRODUCT_SOURCES" "$ROOT/runs/$NAME.product-lods.json" "${lod_args[@]}"
fi

t_lod=$(( $(date +%s) - t_lod0 ))
echo "product LOD ${t_lod}s"

# Prepared models (clean-up + UV2_Model, pipeline/furn_lm.py) are shared through S3, so a worker with an
# empty disk loads a model prepared by an earlier bake. Only runs that publish may add entries.
export LM_MODEL_CACHE_S3="${BAKE_MODEL_CACHE_S3:-$BUCKET/projects/_bake-assets/model-cache}"
export LM_MODEL_CACHE_S3_WRITE="$WRITE"
# Encoded material textures (pipeline/web_opt.py STORE) are shared the same way: same source + encoder = same KTX2.
export WEB_ASSET_STORE_S3="${BAKE_WEB_ASSET_STORE_S3:-$BUCKET/projects/_bake-assets/tex-enc}"
export WEB_ASSET_STORE_S3_WRITE="$WRITE"

# 3) bake -> LOD (one job at a time on this PC)
{ cat "$BASE_ENV"; echo "EB_INPUT_BLEND=$SCENE"; echo "EB_RUN_ROOT=$RUN"; } > "$ROOT/runs/$NAME.env"
t1=$(date +%s)
/usr/bin/time -v -o "$ROOT/runs/$NAME.time" "$EB/run_pipeline.sh" --config "$ROOT/runs/$NAME.env" \
  > "$ROOT/runs/$NAME.run.out" 2>&1 || {
    show_log_tail "$ROOT/runs/$NAME.run.out"
    # The last stderr line becomes the status detail shown in the editor: name the failed step
    # (run_pipeline.sh writes it to logs/last_failed), not the work-folder path.
    failed_step=$(head -n1 "$RUN/logs/last_failed" 2>/dev/null | cut -c1-80 || true)
    step_error=
    if [ -n "$failed_step" ]; then
      # add-on handler errors at file load are not fatal (UVPackmaster's load_post without its prefs): never the reason
      step_error=$(grep -E 'Error|error' "$RUN/logs/${failed_step%% *}.log" 2>/dev/null \
        | grep -vE 'bpy\.app\.handlers|uvpackmaster|register_utils|app_iface' | tail -1 | cut -c1-140 || true)
    fi
    echo "pipeline failed at ${failed_step:-unknown step}${step_error:+: $step_error}" >&2
    exit 1
  }
t_bake=$(( $(date +%s) - t1 ))
# What came from the shared caches (product LODs, model clean-up + UV2) and what this run added.
# Uploaded with the result (web/cache_report.json), since the work folder is emptied after the job.
python3 "$EB/pipeline/cache_report.py" "$ROOT/runs/$NAME.product-lods.json" "$RUN/furn_out" "$RUN/web/cache_report.json" \
  "$RUN/lod0/scene.lod0.blend.json" \
  || echo "cache report failed" >&2
peak_gb=$(awk -F': ' '/Maximum resident/{printf "%.1f", $2/1048576}' "$ROOT/runs/$NAME.time")

t_extra0=$(date +%s)
# rooms + main furniture for the viewer room tour. Optional: a failure only removes the tour.
"${eb_blender:-${BLENDER_BIN:-blender}}" -b "$SCENE" --factory-startup --python "$EB/pipeline/scene_info.py" -- "$RUN/web" \
  > "$ROOT/runs/$NAME.scene_info.log" 2>&1 || echo "scene_info failed (viewer without room tour)" >&2
# CAD-style plan (web/plan.svg: walls cut at 1 m, doors, furniture, room area / size, dimensions). Optional too.
"${eb_blender:-${BLENDER_BIN:-blender}}" -b "$SCENE" --factory-startup --python "$EB/pipeline/scene_plan.py" -- "$RUN/web" "$PROJECT" \
  > "$ROOT/runs/$NAME.scene_plan.log" 2>&1 || echo "scene_plan failed (viewer without 도면)" >&2

# Company logo for the CAD sheet's title block: the enterprise's logoImage (public API) goes into manifest.json.
# Only the enterprise of the request counts; without one there is no logo (never a default enterprise). Optional.
LOGO_ENTERPRISE="${BAKE_SOURCE_ENTERPRISE:-${SHOT_ENTERPRISE:-}}"
[ "$LOGO_ENTERPRISE" != - ] || LOGO_ENTERPRISE=
python3 "$EB/pipeline/enterprise_logo.py" "$API" "$CDN" "$LOGO_ENTERPRISE" "$RUN/web" \
  || echo "enterprise logo failed (CAD sheet without logo)" >&2
# Each product's main preview image (the one made when its 3D model was uploaded) into scene_info.json, for the
# first picture of the viewer's CAD product detail. Optional: without it the detail shows the drawing.
python3 "$EB/pipeline/product_previews.py" "$API" "$CDN" "$RUN/web" \
  || echo "product previews failed (CAD detail without pictures)" >&2

t_extra=$(( $(date +%s) - t_extra0 ))
# whole-job timing next to the pipeline's own run_info.json (logs/steps.tsv covers only run_pipeline.sh)
python3 -c 'import json, sys
out, scene, lod, bake, extra, total, peak = sys.argv[1:8]
json.dump({"scene_s": int(scene), "product_lod_s": int(lod), "pipeline_s": int(bake), "viewer_extras_s": int(extra),
           "before_publish_s": int(total), "pipeline_peak_gb": float(peak) if peak else None}, open(out, "w"), indent=1)' \
  "$RUN/web/job_timing.json" "$t_scene" "$t_lod" "$t_bake" "$t_extra" "$(( $(date +%s) - t0 ))" "${peak_gb:-}" || true
if [ "${BAKE_PUBLISH:-1}" = 0 ]; then
  printf '%s\t%s\t%s\t%s\tscene %ss\tbake %ss\tpeak %sGB\tlocal %s\n' "$(date -Is)" "$ENV_NAME" "$PROJECT" "$UUID" \
    "$t_scene" "$t_bake" "$peak_gb" "$RUN/web" >> "$ROOT/projects.tsv"
  echo "scene ${t_scene}s, bake ${t_bake}s, peak ${peak_gb} GB"
  echo "local $RUN/web"
  exit 0
fi

# 4) S3 + viewer URL (manual runs: dev bucket, queued runs: the bucket of their env)
bake_id="${BAKE_JOB_ID:-$(date +%Y%m%d%H%M%S)-$ENV_NAME}"
publish_args=()
if [ -n "${BAKE_JOB_ID:-}" ]; then
  publish_args=(--bucket "$BUCKET" --cdn "$CDN" --no-latest)
fi
python3 "$EB/pipeline/publish_s3.py" "$RUN" "$PROJECT" "$FLOORPLAN" "$bake_id" "${publish_args[@]}" | tail -1
viewer=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['viewer'])" "$RUN/publish.json")
printf '%s\t%s\t%s\t%s\tscene %ss\tbake %ss\tpeak %sGB\t%s\n' "$(date -Is)" "$ENV_NAME" "$PROJECT" "$UUID" \
  "$t_scene" "$t_bake" "$peak_gb" "$viewer" >> "$ROOT/projects.tsv"
echo "scene ${t_scene}s, bake ${t_bake}s, peak ${peak_gb} GB"
echo "viewer $viewer"
