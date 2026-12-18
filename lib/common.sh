# shellcheck shell=bash
# Shared helpers for run_pipeline.sh: config loading, path conversion, logged steps.
set -Eeuo pipefail

EB_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EB_PIPE="$EB_REPO/pipeline"
EB_QA="$EB_REPO/qa"

die() { echo "ERROR: $*" >&2; [ -n "${EB_LOG_DIR:-}" ] && echo "$(date -Is) ERROR: $*" >> "$EB_LOG_DIR/pipeline.log"; exit 1; }

# Windows path (C:\x or C:/x) -> Linux path under WSL; Linux paths pass through.
to_linux() {
  local p="$1"
  [ -z "$p" ] && { echo ""; return; }
  if [[ "$p" =~ ^[A-Za-z]:[\\/] ]]; then
    command -v wslpath >/dev/null || die "Windows path '$p' outside WSL (no wslpath)"
    wslpath -u "$p"
  else
    echo "$p"
  fi
}

# Linux path -> Windows path, for arguments of a Windows .exe called from WSL.
to_windows() { wslpath -w "$1"; }
is_windows_exe() { [[ "$1" == *.exe ]]; }

# load_config <file>: variables already in the environment are kept (env > file).
load_config() {
  local f="$1" saved
  [ -f "$f" ] || die "config file not found: $f"
  saved="$(declare -px 2>/dev/null | grep -E '^declare -x EB_' | sed 's/^declare -x /export /' || true)"
  set -a
  # shellcheck disable=SC1090
  source <(tr -d '\r' < "$f")
  set +a
  eval "$saved"
  local v
  for v in EB_BLENDER EB_DENOISE_BLENDER EB_WEBOPT_TOOLS EB_SIMPLEBAKE_PARENT EB_POLICY_DIR EB_INPUT_BLEND EB_SPACE_UNWRAP EB_QA_REF \
           EB_RUN_ROOT EB_WEB_BASE EB_MODEL_CACHE EB_WEB_ASSET_STORE; do
    export "$v=$(to_linux "${!v:-}")"
  done
  : "${EB_DENOISE_BLENDER:=$EB_BLENDER}"
  export EB_DENOISE_BLENDER
  # repo-relative asset paths
  if [ -n "${EB_SPACE_WHITE_GROUP:-}" ] && [[ "$EB_SPACE_WHITE_GROUP" != /* ]]; then
    EB_SPACE_WHITE_GROUP="$EB_REPO/$EB_SPACE_WHITE_GROUP"
  fi
  export EB_SPACE_WHITE_GROUP="${EB_SPACE_WHITE_GROUP:-}"
}

require_file() { [ -e "$1" ] || die "missing $2: $1"; }

# Versions the pipeline was measured with; a different Blender is refused.
check_tools() {
  require_file "$EB_BLENDER" "Blender (EB_BLENDER)"
  local ver
  ver="$("$EB_BLENDER" -b --factory-startup --version 2>/dev/null | grep -m1 -oE 'Blender [0-9.]+' || true)"
  [ "$ver" = "Blender 5.3.0" ] || die "Blender 5.3.0 required, found '$ver' ($EB_BLENDER)"
  require_file "$EB_SIMPLEBAKE_PARENT/SimpleBake/__init__.py" "SimpleBake add-on (EB_SIMPLEBAKE_PARENT)"
  grep -q '"version": (2, 9, 11)' "$EB_SIMPLEBAKE_PARENT/SimpleBake/__init__.py" \
    || echo "WARN: SimpleBake is not 2.9.11" | tee -a "$EB_LOG_DIR/pipeline.log"
  if [ "${FURN_MODE:-high}" = low ]; then require_file "$EB_POLICY_DIR/policy.py" "policy module (EB_POLICY_DIR)"; fi
}

# step <name> <command...>: output to logs/<name>.log, wall time to steps.tsv, stop on failure.
# Blender runs use --python-exit-code 1 (a script exception = exit 1); each step also checks
# its expected outputs. Load-time add-on handler errors (KeyError in load_post) are not fatal.
step() {
  local name="$1"; shift
  local log="$EB_LOG_DIR/$name.log" t0 rc
  t0=$(date +%s.%N)
  echo "$(date -Is) START $name" | tee -a "$EB_LOG_DIR/pipeline.log"
  # The editor moves past 'LOD done' when the space / furniture work starts, not only when their bake starts: a heavy
  # floorplan spent 36 min after LOD (unwrap, web model, GLIM setup) with no change on screen (prod 2026-12-10).
  if [ -n "${BAKE_PROGRESS_FILE:-}" ]; then
    case "$name" in
      space_unwrap) printf '{"stage": "space", "state": "running"}\n' >> "$BAKE_PROGRESS_FILE" 2>/dev/null || true ;;
      furn_unwrap) printf '{"stage": "furniture", "state": "running"}\n' >> "$BAKE_PROGRESS_FILE" 2>/dev/null || true ;;
    esac
  fi
  { echo "# $(date -Is)"; printf '# %q ' "$@"; echo; } > "$log"
  set +e
  "$@" >> "$log" 2>&1
  rc=$?
  set -e
  local sec; sec=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}')
  printf '%s\t%s\t%s\n' "$name" "$sec" "$rc" >> "$EB_LOG_DIR/steps.tsv"
  if [ $rc -ne 0 ]; then
    echo "$name rc=$rc" > "$EB_LOG_DIR/last_failed"
    echo "$(date -Is) FAIL $name rc=$rc ${sec}s, last lines of $log:" | tee -a "$EB_LOG_DIR/pipeline.log"
    grep -E 'Traceback|Error|error' "$log" | tail -5 | tee -a "$EB_LOG_DIR/pipeline.log" || true
    tail -15 "$log" | tee -a "$EB_LOG_DIR/pipeline.log"
    exit $rc
  fi
  echo "$(date -Is) DONE  $name ${sec}s" | tee -a "$EB_LOG_DIR/pipeline.log"
}

blender() { "$EB_BLENDER" -b --python-exit-code 1 "$@"; }

# Delete a test cache only: it must carry the marker this script writes, sit under the run
# root, and not be (or contain) any protected cache.
reset_test_cache() {
  local d; d="$(realpath -m "$1")"
  local root; root="$(realpath -m "$EB_RUN_ROOT")"
  [[ "$d/" == "$root/"* ]] || die "refusing to clear cache outside the run root: $d"
  local p
  IFS=':' read -ra prot <<< "${EB_MODEL_CACHE_PROTECTED:-}"
  for p in "${prot[@]}"; do
    [ -z "$p" ] && continue
    p="$(realpath -m "$(to_linux "$p")")"
    [[ "$d" == "$p" || "$p/" == "$d/"* || "$d/" == "$p/"* ]] && die "refusing to clear protected cache: $d ($p)"
  done
  if [ -d "$d" ]; then
    [ -f "$d/.eb_test_cache" ] || die "refusing to clear $d: no .eb_test_cache marker"
    find "$d" -mindepth 1 -maxdepth 1 \( -name '*.blend' -o -name '*.json' \) -delete
  fi
  mkdir -p "$d"; touch "$d/.eb_test_cache"
}
