#!/usr/bin/env bash
# Space + furniture lightmap bake, end to end, from this repository's pipeline/ and qa/.
# Usage: ./run_pipeline.sh [--config FILE] [--from STAGE] [--to STAGE] [--fresh-cache] [--verify-warm]
#   --config       settings file (default config/local.env, else config/example.env)
#   --from/--to    run a slice of: space_unwrap space_prebake furn_unwrap repack furn_prebake
#                  bake_space bake_furniture post denoise web qa
#   --fresh-cache  use an empty test model cache under the run root (never the EB_MODEL_CACHE_PROTECTED ones)
#   --verify-warm  after furn_unwrap, unwrap again from the filled cache and require identical hashes
source "$(dirname "$0")/lib/common.sh"

STAGES=(space_unwrap space_prebake furn_unwrap repack furn_prebake bake_space bake_furniture post denoise web qa)
CFG="" FROM="${STAGES[0]}" TO="${STAGES[-1]}" FRESH=0 WARM=0
while [ $# -gt 0 ]; do
  case "$1" in
    --config) CFG="$2"; shift 2 ;;
    --from) FROM="$2"; shift 2 ;;
    --to) TO="$2"; shift 2 ;;
    --fresh-cache) FRESH=1; shift ;;
    --verify-warm) WARM=1; shift ;;
    *) die "unknown option $1" ;;
  esac
done
[ -z "$CFG" ] && { CFG="$EB_REPO/config/local.env"; [ -f "$CFG" ] || CFG="$EB_REPO/config/example.env"; }
load_config "$CFG"
idx() { local i; for i in "${!STAGES[@]}"; do [ "${STAGES[$i]}" = "$1" ] && { echo "$i"; return; }; done; die "unknown stage $1"; }
I0=$(idx "$FROM"); I1=$(idx "$TO")

R="$EB_RUN_ROOT"
SW="$R/space"; SOUT="$R/space_out"; FW="$R/furn"; FOUT="$R/furn_out"; P="$R/prebake"
RAW="$R/bake/raw"; POST="$R/bake/post"; DN="$R/bake/dn"; PNG="$R/bake/png"; WEB="$R/web"; QAD="$R/qa"
export EB_LOG_DIR="$R/logs"
mkdir -p "$SW" "$SOUT" "$FW" "$FOUT" "$P" "$RAW" "$POST" "$DN" "$PNG" "$WEB" "$QAD" "$EB_LOG_DIR"
check_tools
if [ $FRESH = 1 ]; then
  EB_MODEL_CACHE="$R/model_cache_test"
  [ $I0 -le "$(idx furn_unwrap)" ] && reset_test_cache "$EB_MODEL_CACHE"
fi
{
  echo "# $(date -Is) config=$CFG fresh_cache=$FRESH from=$FROM to=$TO"
  echo "repo $(git -C "$EB_REPO" rev-parse --short HEAD) $(git -C "$EB_REPO" status --porcelain | wc -l) uncommitted files"
  env | grep -E '^EB_' | sort
} >> "$EB_LOG_DIR/pipeline.log"
unset LM_UV2_CACHE LM_REPACK_REUNWRAP          # legacy switches must not leak in from the shell
export LM_MODEL_CACHE=1 LM_MODEL_CACHE_DIR="$EB_MODEL_CACHE" LM_DEVICE="$EB_DEVICE" LM_GPU_IDS="${EB_GPU_IDS:-}"
POLICY="${EB_POLICY_DIR:--}"
want() { local i; i=$(idx "$1"); [ "$i" -ge "$I0" ] && [ "$i" -le "$I1" ]; }

# atlas_hash: geometry + material index + UV2_Model + atlas UV of the repacked furniture mesh.
# Same hash = an earlier web GLB + lightmap of that hash still fit this scene (preview_ready).
atlas_hash() {
  local b="$FW/furn_unwrap_high.blend" f="$FW/atlas_hash.txt"
  if [ ! -s "$f" ] || [ "$b" -nt "$f" ]; then
    blender --python "$EB_QA/unwrap_hash.py" -- "$b" "$FW/atlas_hash.json" >> "$EB_LOG_DIR/atlas_hash.log" 2>&1 \
      || die "atlas hash failed (logs/atlas_hash.log)"
    python3 -c "import hashlib,json,sys;d=json.load(open(sys.argv[1]));print(hashlib.sha1(json.dumps(d,sort_keys=True).encode()).hexdigest()[:16])" \
      "$FW/atlas_hash.json" > "$f"
  fi
  cat "$f"
}
# safety net: any failed step leaves state 'failed' with the step name (no endless loading)
on_exit() {
  local rc=$?
  if [ $rc -ne 0 ] && [ -f "$WEB/bake_status.json" ]; then
    python3 "$EB_PIPE/bake_status.py" "$WEB" failed --error "$(cat "$EB_LOG_DIR/last_failed" 2>/dev/null || echo "exit $rc")" || true
  fi
}
trap on_exit EXIT
if want bake_space || want bake_furniture; then
  python3 "$EB_PIPE/bake_status.py" "$WEB" baking --atlas-hash "$(atlas_hash)"
  if [ -n "${EB_PREVIEW_WEB:-}" ] && [ -f "$EB_PREVIEW_WEB/bake_status.json" ]; then
    prev=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('atlas_hash',''))" "$EB_PREVIEW_WEB/bake_status.json")
    if [ "$prev" = "$(atlas_hash)" ]; then
      python3 "$EB_PIPE/bake_status.py" "$WEB" preview_ready --atlas-hash "$prev" --source "$EB_PREVIEW_WEB"
    else
      echo "$(date -Is) no preview: atlas_hash $(atlas_hash) != $prev ($EB_PREVIEW_WEB)" | tee -a "$EB_LOG_DIR/pipeline.log"
    fi
  fi
fi

# ---------------------------------------------------------------- space
if want space_unwrap; then
  if [ -n "${EB_SPACE_UNWRAP:-}" ]; then
    # the scene's own unwrap blend as input (the original EB_INPUT_BLEND is not available)
    require_file "$EB_SPACE_UNWRAP" "space unwrap blend (EB_SPACE_UNWRAP)"
    step space_unwrap cp "$EB_SPACE_UNWRAP" "$SW/space_unwrap.blend"
  else
    require_file "$EB_INPUT_BLEND" "input blend (EB_INPUT_BLEND)"
    step space_unwrap blender --python "$EB_PIPE/space_lm.py" -- unwrap "$EB_INPUT_BLEND" "$SW" "$SOUT" "$EB_SIMPLEBAKE_PARENT"
  fi
  step space_drop_flat blender --python "$EB_PIPE/space_drop_flat.py" -- "$SW/space_unwrap.blend"
  require_file "$SW/space_unwrap.blend" "space unwrap"
fi
if want space_prebake; then
  step space_prebake env LM_PREBAKE_ONLY=1 "$EB_BLENDER" -b --python-exit-code 1 --python "$EB_PIPE/space_lm.py" -- \
    bake - "$SW" "$SOUT" "$EB_SIMPLEBAKE_PARENT"
  step space_white blender --python "$EB_PIPE/white_materials.py" -- "$SW/space_bake_working.blend" "$P/space_prebake_white.blend" \
    ${EB_SPACE_WHITE_GROUP:+"$EB_SPACE_WHITE_GROUP"}
  step space_repack blender --python "$EB_PIPE/space_repack.py" -- "$P/space_prebake_white.blend" "$P/space_prebake_4k_white.blend"
  require_file "$P/space_prebake_4k_white.blend" "space prebake"
fi

# ---------------------------------------------------------------- furniture
FURN_ENV=(env FURN_MODE=high LM_TILE=4096 LM_MAX_TILES=8 LM_NO_ORIENT=1 LM_PX_PER_CM=1.0 LM_MIN_TEXELS_PER_FACE=4)
if want furn_unwrap; then
  step furn_unwrap "${FURN_ENV[@]}" "$EB_BLENDER" -b --python-exit-code 1 --python "$EB_PIPE/furn_lm.py" -- \
    unwrap "$SW" "$FW" "$FOUT" "$EB_SIMPLEBAKE_PARENT" "$POLICY"
  require_file "$FW/furn_unwrap_high.blend" "furniture unwrap"
  step unwrap_hash blender --python "$EB_QA/unwrap_hash.py" -- "$FW/furn_unwrap_high.blend" "$QAD/unwrap_hash_cold.json"
  if [ $WARM = 1 ]; then
    mkdir -p "$R/furn_warm" "$R/furn_warm_out"
    step furn_unwrap_warm "${FURN_ENV[@]}" "$EB_BLENDER" -b --python-exit-code 1 --python "$EB_PIPE/furn_lm.py" -- \
      unwrap "$SW" "$R/furn_warm" "$R/furn_warm_out" "$EB_SIMPLEBAKE_PARENT" "$POLICY"
    step unwrap_hash_warm blender --python "$EB_QA/unwrap_hash.py" -- "$R/furn_warm/furn_unwrap_high.blend" "$QAD/unwrap_hash_warm.json"
    cmp -s <(python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(sorted(d.items()))" "$QAD/unwrap_hash_cold.json") \
           <(python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(sorted(d.items()))" "$QAD/unwrap_hash_warm.json") \
      || die "cold and warm unwrap differ: $QAD/unwrap_hash_cold.json vs unwrap_hash_warm.json"
    echo "$(date -Is) cold == warm unwrap" | tee -a "$EB_LOG_DIR/pipeline.log"
  fi
fi
if want repack; then
  cp "$FW/furn_unwrap_high.blend" "$FW/furn_unwrap_high_base.blend"
  step repack env LM_TILE=4096 LM_MAX_TILES=4 LM_MAX_BOOST=2 "$EB_BLENDER" -b --python-exit-code 1 \
    --python "$EB_PIPE/lm_repack.py" -- "$FW/furn_unwrap_high_base.blend" "$FW/furn_unwrap_high.blend"
fi
if want furn_prebake; then
  step furn_prebake env FURN_MODE=high LM_TILE=4096 LM_SAVE_PREBAKE="$P/furniture_prebake.blend" LM_PREBAKE_ONLY=1 \
    "$EB_BLENDER" -b --python-exit-code 1 --python "$EB_PIPE/furn_lm.py" -- bake "$SW" "$FW" "$FOUT" "$EB_SIMPLEBAKE_PARENT" "$POLICY"
  step furn_white blender --python "$EB_PIPE/white_materials.py" -- "$P/furniture_prebake.blend" "$P/furniture_prebake_white.blend"
  step furn_normals env LM_SMART_NORMALS=0 "$EB_BLENDER" -b --python-exit-code 1 --python "$EB_PIPE/normals_fix.py" -- \
    "$P/furniture_prebake_white.blend" "$P/furniture_prebake_nf.blend" x
  step furn_space_repack blender --python "$EB_PIPE/space_repack.py" -- "$P/furniture_prebake_nf.blend" "$P/furniture_prebake_nf.blend"
  rm -f "$P"/*.blend1
fi

# ---------------------------------------------------------------- Combined bake (GPU monitor + Cycles debug log)
bake_obj() {  # <tag> <in.blend> <out.blend> <object> <samples> [extra env...]   (runs inside step: check every exit code)
  local tag="$1" in="$2" out="$3" obj="$4" spp="$5"; shift 5
  local mlog="$EB_LOG_DIR/bake_$tag.gpu.csv" blog="$EB_LOG_DIR/bake_$tag.blender.log" rc=0
  "$EB_REPO/lib/gpu_monitor.sh" "$mlog" &
  local mp=$!
  env LM_SAMPLES="$spp" LM_NO_SOLVER=1 "$@" "$EB_BLENDER" -b --debug-cycles --python-exit-code 1 \
    --python "$EB_PIPE/combined_setup.py" -- "$in" "$out" "$obj" "$EB_TILE_PX" "$RAW" > "$blog" 2>&1 || rc=$?
  kill "$mp" 2>/dev/null; wait "$mp" 2>/dev/null
  grep -E '^(DEVICE|BAKE_DEVICE|SOLVER_OFF|ORIENT|SETUP|BAKED|TWO_SIDED|TOTAL|PHASE_END)|Traceback|Error' "$blog" | cut -c1-600
  if [ $rc -ne 0 ]; then tail -30 "$blog"; return $rc; fi
  python3 "$EB_QA/bake_timing.py" "$blog" "$mlog" "$QAD/bake_timing_$tag.json"
}
# Page split (EB_PAGE_GROUPS="1001,1004 1002,1003"): one setup run (orient probe, setup blend,
# alpha sheet), then one worker per page group on the saved setup blend. Each worker loads the
# whole scene (shadows from all space and furniture) and bakes only its pages. Worker k gets GPU
# EB_GPU_IDS[k mod n]; EB_PAGE_PARALLEL=1 starts them together (one GPU each), else in turn.
bake_pages() {
  local spp="$1" in="$P/furniture_prebake_in.blend" setup="$P/furniture_prebake_combined.blend" k=0 pids=() rc=0
  bake_obj furniture_setup "$in" "$setup" Furniture_High "$spp" LM_SKIP_COMBINED=1 LM_ORIENT=1 LM_PROBE_PX=512 LM_ALPHA_SHEET=1 || return $?
  IFS=',' read -ra gpus <<< "${EB_GPU_IDS:-0}"
  for grp in $EB_PAGE_GROUPS; do
    local gid="${gpus[$((k % ${#gpus[@]}))]}"
    mkdir -p "$P/pages/w$k"
    if [ "${EB_PAGE_PARALLEL:-0}" = 1 ]; then
      bake_obj "furniture_page$k" "$setup" "$P/pages/w$k/unsaved.blend" Furniture_High "$spp" \
        LM_TILES="$grp" LM_NO_SAVE=1 LM_TWO_SIDED=sheet LM_GPU_IDS="$gid" & pids+=($!)
    else
      bake_obj "furniture_page$k" "$setup" "$P/pages/w$k/unsaved.blend" Furniture_High "$spp" \
        LM_TILES="$grp" LM_NO_SAVE=1 LM_TWO_SIDED=sheet LM_GPU_IDS="$gid" || return $?
    fi
    k=$((k + 1))
  done
  for p in "${pids[@]}"; do wait "$p" || rc=$?; done
  return $rc
}
if want bake_space; then
  ln -sf "$P/space_prebake_4k_white.blend" "$P/space_prebake_in.blend"
  step bake_space bake_obj space "$P/space_prebake_in.blend" "$P/space_prebake_combined.blend" Space_Lightmap "$EB_SPACE_SAMPLES"
fi
if want bake_furniture; then
  ln -sf "$P/furniture_prebake_nf.blend" "$P/furniture_prebake_in.blend"
  if [ -n "${EB_PAGE_GROUPS:-}" ]; then
    step bake_furniture bake_pages "$EB_FURN_SAMPLES"
  else
    step bake_furniture bake_obj furniture "$P/furniture_prebake_in.blend" "$P/furniture_prebake_combined.blend" Furniture_High \
      "$EB_FURN_SAMPLES" LM_ORIENT=1 LM_PROBE_PX=512 LM_TWO_SIDED=sheet LM_ALPHA_SHEET=1
  fi
fi

# ---------------------------------------------------------------- fill, denoise, PNG
if want post; then
  step post_furniture "$EB_BLENDER" -b --factory-startup --python-exit-code 1 --python "$EB_PIPE/combined_post.py" -- "$RAW" "$POST" Furniture_High_combined 3
  step post_space "$EB_BLENDER" -b --factory-startup --python-exit-code 1 --python "$EB_PIPE/combined_post.py" -- "$RAW" "$POST" Space_Lightmap_combined 3
fi
if want denoise; then
  cp "$POST"/*.exr "$DN/"
  ls "$DN"/*.exr > "$DN/list.txt"
  if is_windows_exe "$EB_DENOISE_BLENDER"; then        # WSL -> Windows Blender (GPU compositor): Windows paths
    while read -r f; do to_windows "$f"; done < "$DN/list.txt" > "$DN/list_win.txt"
    step denoise "$EB_DENOISE_BLENDER" -b --factory-startup --python-exit-code 1 --python "$(to_windows "$EB_PIPE/gpu_dn_win.py")" -- \
      "$EB_DENOISE_DEVICE" "@$(to_windows "$DN/list_win.txt")"
  else
    step denoise "$EB_DENOISE_BLENDER" -b --factory-startup --python-exit-code 1 --python "$EB_PIPE/gpu_dn_win.py" -- \
      "$EB_DENOISE_DEVICE" "@$DN/list.txt"
  fi
  mapfile -t EXRS < "$DN/list.txt"
  step png "$EB_BLENDER" -b --factory-startup --python-exit-code 1 --python "$EB_PIPE/exr_to_agx_png.py" -- "$PNG" "${EXRS[@]}"
  rm -f "$DN/list.txt" "$DN/list_win.txt"
fi

# ---------------------------------------------------------------- web: baked_ready first, optimized_ready after
# (docs/async_web_export.md). EB_WEB_ASYNC=1 runs web_opt in the background while QA goes on.
web_opt_job() {
  step web_opt env EB_WEBOPT_TOOLS="$EB_WEBOPT_TOOLS" WEB_ASSET_STORE="$EB_WEB_ASSET_STORE" python3 "$EB_PIPE/web_opt.py" "$WEB"
  python3 "$EB_PIPE/bake_status.py" "$WEB" optimized_ready --atlas-hash "$(atlas_hash)"
}
WEBOPT_PID=""
if want web; then
  require_file "$EB_WEB_BASE/manifest.json" "web base (EB_WEB_BASE)"
  rsync -a --delete --exclude glbtest --exclude plannertest --exclude lm_fast --exclude lmc --exclude 'furniture*.glb' \
    --exclude '*_before*' --exclude 'debug_*' --exclude bake_status.json "$EB_WEB_BASE/" "$WEB/"
  step web_glb env FURN_MODE=high "$EB_BLENDER" -b --python-exit-code 1 --python "$EB_PIPE/furn_web.py" -- "$FW" "$FOUT" "$SOUT" "$WEB"
  step web_manifest python3 "$EB_PIPE/web_manifest_combined.py" "$WEB" "$EB_FURN_SAMPLES" "$EB_SPACE_SAMPLES"
  mkdir -p "$WEB/lmc"
  rm -f "$WEB"/lmc/*.ktx2 "$WEB"/lmc/*_p.png
  cp "$PNG"/Furniture_High_combined.*.png "$PNG"/Space_Lightmap_combined.*.png "$RAW"/Furniture_High_alpha.*.png "$WEB/lmc/"
  # baked_ready gate: the GLB's TEXCOORD_1 must be the atlas UV the bake used
  step atlas_check blender --python "$EB_QA/glb_atlas_check.py" -- "$P/furniture_prebake_combined.blend" \
    "$WEB/furniture_high.glb" "$WEB/manifest.json" "$QAD/atlas_check.json"
  step status_baked python3 "$EB_PIPE/bake_status.py" "$WEB" baked_ready --atlas-hash "$(atlas_hash)"
  if [ "${EB_WEB_ASYNC:-0}" = 1 ]; then
    web_opt_job & WEBOPT_PID=$!
    echo "$(date -Is) web_opt started in the background (pid $WEBOPT_PID)" | tee -a "$EB_LOG_DIR/pipeline.log"
  else
    web_opt_job
  fi
fi

# ---------------------------------------------------------------- QA
if want qa; then
  if [ -n "${EB_QA_REF:-}" ]; then
    step qa_result blender --python "$EB_PIPE/combined_result.py" -- "$P/furniture_prebake_combined.blend" "$QAD/qa_result.blend" \
      "Furniture_High=$DN/Furniture_High_combined.<UDIM>.exr" "Space_Lightmap=$DN/Space_Lightmap_combined.<UDIM>.exr"
    step qa_render blender --python "$EB_QA/qa_render.py" -- "$QAD/qa_result.blend" "$QAD/new"
    rm -f "$QAD/qa_result.blend" "$QAD/qa_result.blend1"
    step qa_compare python3 "$EB_QA/qa_compare.py" "$(to_linux "$EB_QA_REF")" "$QAD/new" "$QAD"
  fi
fi
if [ -n "$WEBOPT_PID" ]; then
  wait "$WEBOPT_PID" || die "background web_opt failed (logs/web_opt.log)"
fi
echo "$(date -Is) PIPELINE DONE $FROM..$TO" | tee -a "$EB_LOG_DIR/pipeline.log"
column -t "$EB_LOG_DIR/steps.tsv" | tail -40
