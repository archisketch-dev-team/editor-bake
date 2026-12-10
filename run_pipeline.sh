#!/usr/bin/env bash
# Space + furniture lightmap bake, end to end, from this repository's pipeline/ and qa/.
# Usage: ./run_pipeline.sh [--config FILE] [--from STAGE] [--to STAGE] [--fresh-cache] [--verify-warm]
#   --config       settings file (default config/local.env, else config/example.env)
#   --from/--to    run a slice of: space_unwrap space_prebake furn_unwrap repack furn_prebake
#                  bake_space bake_furniture post denoise web qa
#   --fresh-cache  use an empty test model cache under the run root (never the EB_MODEL_CACHE_PROTECTED ones)
#   --verify-warm  after furn_unwrap, unwrap again from the filled cache and require identical hashes
source "$(dirname "$0")/lib/common.sh"
ORIG_ARGS=("$@")      # a GLIM step that fails runs the pipeline again on Cycles with the same arguments (on_exit)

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
# A second writer could otherwise erase or replace a page between baking it and recording it.
exec 9>"$R/.pipeline.lock"
flock -n 9 || { echo "A pipeline is already writing $R" >&2; exit 1; }
rm -f "$EB_LOG_DIR/last_failed"       # only this run's failed step decides the GLIM -> Cycles fallback (on_exit)
check_tools
if [ $FRESH = 1 ]; then
  EB_MODEL_CACHE="$R/model_cache_test"
  [ $I0 -le "$(idx furn_unwrap)" ] && reset_test_cache "$EB_MODEL_CACHE"
fi
{
  echo "# $(date -Is) config=$CFG fresh_cache=$FRESH from=$FROM to=$TO"
  if revision=$(git -C "$EB_REPO" rev-parse --short HEAD 2>/dev/null); then
    echo "repo $revision $(git -C "$EB_REPO" status --porcelain | wc -l) uncommitted files"
  else
    echo "repo packaged"
  fi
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
  # A GLIM step failed (GPU without Vulkan ray query, out of GPU or host memory on a big floorplan): bake the same run
  # once more on Cycles instead of failing the job. The stages before the bake are cached, so only the bake reruns.
  # EB_GLIM_FALLBACK=0 turns this off (fail as before).
  if [ $rc -ne 0 ] && [ "${EB_BAKE_ENGINE_USED:-cycles}" = glim ] && [ "${EB_GLIM_FALLBACK:-1}" = 1 ] &&
     grep -q '^glim_' "$EB_LOG_DIR/last_failed" 2>/dev/null; then
    echo "$(date -Is) GLIM failed at $(head -n1 "$EB_LOG_DIR/last_failed"): baking again on Cycles" | tee -a "$EB_LOG_DIR/pipeline.log" >&2
    wait 2>/dev/null || true                 # the web stage that runs next to the bake holds the run lock (fd 9)
    mv "$EB_LOG_DIR/last_failed" "$EB_LOG_DIR/glim_failed"
    trap - EXIT
    exec 9>&-
    EB_BAKE_ENGINE=cycles EB_GLIM_FALLBACK=0 exec "$0" "${ORIG_ARGS[@]}"
  fi
  if [ $rc -ne 0 ] && [ -f "$WEB/bake_status.json" ]; then
    python3 "$EB_PIPE/bake_status.py" "$WEB" failed --error "$(cat "$EB_LOG_DIR/last_failed" 2>/dev/null || echo "exit $rc")" || true
  fi
}
trap on_exit EXIT
# ---------------------------------------------------------------- stage cache
# A stage is skipped when its key (inputs: file size + mtime, code files, settings, and the key
# of the stage before it) equals the key of its last successful run and its outputs exist.
# EB_STAGE_CACHE=0 runs everything. Lighting / HDRI live in the scene blend, so a light change
# re-runs every stage after the input (the per-model cache still makes the unwrap warm).
SK="$R/.stage_keys"; mkdir -p "$SK"
key() {
  for a in "$@"; do
    if [ -d "$a" ]; then find "$a" -type f -printf '%P %s %T@\n' | sort
    elif [ -f "$a" ]; then stat -L -c '%n %s %Y' "$a"
    else echo "$a"; fi
  done | sha1sum | cut -c1-16
}
code() { local f; for f in "$@"; do sha1sum "$EB_PIPE/$f" "$EB_QA/$f" 2>/dev/null; done | sha1sum | cut -c1-16; }
# post / png of the GLIM path only read and write EXR / PNG, so they run in the Python bundled in the Blender folder
# (<blender dir>/<ver>/python/bin/python3*: numpy, OpenEXR, OpenImageIO, PyOpenColorIO) without starting Blender.
# EB_POST_BLENDER=1 = the old `blender -b` runs; EB_POST_PYTHON overrides the interpreter. Without a bundled
# Python (blender on PATH only) it falls back to Blender too. Prints the command prefix.
post_runner_blender() { echo "'$EB_BLENDER' -b --factory-startup --python-exit-code 1 --python"; }
post_runner() {
  if [ "${EB_POST_BLENDER:-0}" != 1 ] && [ "$USE_GLIM" = 1 ]; then
    local py="${EB_POST_PYTHON:-}" bdir
    if [ -z "$py" ]; then
      bdir="$(dirname "$(readlink -f "$EB_BLENDER")")"
      py="$(ls "$bdir"/*/python/bin/python3.[0-9]* 2>/dev/null | head -1 || true)"
    fi
    if [ -n "$py" ] && [ -x "$py" ] && "$py" -c 'import numpy, OpenEXR, OpenImageIO, PyOpenColorIO' 2>/dev/null; then
      echo "'$py'"; return
    fi
  fi
  post_runner_blender
}
fresh() {  # <stage> <key> <outputs...>: true = must run
  local s="$1" k="$2"; shift 2
  [ "${EB_STAGE_CACHE:-1}" = 1 ] || return 0
  [ "$(cat "$SK/$s" 2>/dev/null)" = "$k" ] || return 0
  local f; for f in "$@"; do [ -e "$f" ] || return 0; done
  echo "$(date -Is) CACHED $s (key $k)" | tee -a "$EB_LOG_DIR/pipeline.log"
  printf '%s\t0.0\tcached\n' "$s" >> "$EB_LOG_DIR/steps.tsv"
  return 1
}
done_stage() { echo "$2" > "$SK/$1"; }
SRC_SCENE="${EB_SPACE_UNWRAP:-$EB_INPUT_BLEND}"
# LOD0 (EB_LOD0_ERROR, e.g. 0.001 = 0.1 % of each mesh's size): fewer faces per mesh before anything else
# (glb-lod-optimizer scripts/build_reduced_blend.py; meshes with shape keys / vertex groups, small meshes and
# meshes whose bounds move stay as they are). The bake, the web GLB and LOD1 / LOD2 are all made from it.
# On by default (0.001) since the scene face budget is off: shape-bounded per mesh, instances share it.
# EB_LOD0_ERROR= (empty) keeps the original meshes.
EB_LOD0_ERROR="${EB_LOD0_ERROR-0.001}"
# Loose parts smaller than this (bolts, screws) are deleted first, so LOD0 / LOD1 / LOD2 never carry them.
# Parts no ray can see from outside their mesh (inner rails, frames) go too (glb-lod-optimizer hidden_parts.py).
# Millimetres; the scene unit is 0.1 m. 0 keeps every part.
DROP_PART=$(awk -v mm="${EB_DROP_PART_MM:-15}" 'BEGIN { printf "%g", mm / 100 }')
# LOD0 keeps the uploaded mesh (2026-12-04, quality over triangle count): meshes of EB_LOD0_KEEP_MAX_TRIS triangles or
# fewer stay exactly as uploaded (no part drop, no decimation); heavier ones lose only hidden parts and are simplified
# within EB_LOD0_ERROR with every UV seam locked (build_reduced_blend.py REDUCE_KEEP_MAX_TRIS). 0 = the old rule
# (bolt drop + permissive decimation of every mesh). The BDCG office: 16.6 M placed triangles -> about 29 M.
# EB_LOD0_PLACED_BUDGET bounds the bake memory (alpha_bake peak 23.7 GB of 28 at 16.6 M placed): over it, the kept
# meshes with the most placed triangles get the same UV-locked, shading-guarded reduction until the scene fits. 0 = off.
LOD0_KEEP="${EB_LOD0_KEEP_MAX_TRIS-100000}"
LOD0_BUDGET="${EB_LOD0_PLACED_BUDGET-18000000}"
LOD_TOOL="${EB_LOD_TOOL:-$HOME/.local/webopt/glb-lod-optimizer}"
if [ -n "$EB_LOD0_ERROR" ]; then
  L0="$R/lod0/scene.lod0.blend"
  K_L0=$(key "$SRC_SCENE" "$LOD_TOOL/scripts/build_reduced_blend.py" "$LOD_TOOL/scripts/hidden_parts.py" "$LOD_TOOL/scripts/geometry_glb.js" \
    "$LOD_TOOL/src/geometry-budget.js" "$EB_LOD0_ERROR" "${EB_LOD0_MIN_TRIS:-2000}" "drop $DROP_PART" "scene ${EB_LOD0_SCENE_MIN_TRIS:-5000000}" \
    "keep ${LOD0_KEEP:-0}" "budget ${LOD0_BUDGET:-0}")
  if want space_unwrap && fresh lod0 "$K_L0" "$L0"; then
    require_file "$SRC_SCENE" "scene for LOD0"
    mkdir -p "$R/lod0"; rm -f "$L0" "$L0.json"          # the script refuses to overwrite
    # Each product mesh's LOD0 is taken from the cache first (EB_LOD0_CACHE, default <model cache>/lod0);
    # a mesh not there yet is reduced and stored, so the next scene with that product skips it.
    # A queue Job starts with an empty disk (emptyDir), so the heavy meshes' entries (over the keep limit, or reduced
    # for the placed budget) are also shared through S3 next to the furn_lm model cache: <LM_MODEL_CACHE_S3>/lod0,
    # same helper and write rule (LM_MODEL_CACHE_S3_WRITE). Without it every bake reduced them again (BDCG lod0 151 s).
    L0_CACHE="${EB_LOD0_CACHE-${EB_MODEL_CACHE:+$EB_MODEL_CACHE/lod0}}"
    L0_SHARED=
    if [ -n "$L0_CACHE" ] && [ -n "${LM_MODEL_CACHE_S3:-}" ]; then
      L0_SHARED=$(python3 -c 'import json, sys; b, _, p = sys.argv[3].partition("/"); print(json.dumps(sys.argv[1:3] + [b, (p.strip("/") + "/lod0").lstrip("/")] + sys.argv[4:]))' \
        python3 "$EB_PIPE/model_cache_s3.py" "$LM_MODEL_CACHE_S3" "$L0_CACHE" "${LM_MODEL_CACHE_S3_WRITE:-0}" --optional-blend)
    fi
    # EB_LOD0_SCENE_MIN_TRIS (5 M): a scene with fewer placed triangles keeps its meshes (bolts / hidden parts still go).
    # The reduction took a 415 k-triangle flat to 94 k (130 k-face sofa -> 10 %, faceted cushions, 2026-11-25).
    step lod0 env KIROCREW_SCRATCH="$R/lod0" REDUCE_DROP_PART="$DROP_PART" REDUCE_SCENE_MIN_TRIS="${EB_LOD0_SCENE_MIN_TRIS:-5000000}" \
      REDUCE_KEEP_MAX_TRIS="${LOD0_KEEP:-0}" REDUCE_KEEP_PLACED_BUDGET="${LOD0_BUDGET:-0}" \
      REDUCE_CACHE="$L0_CACHE" REDUCE_CACHE_SHARED="$L0_SHARED" "$EB_BLENDER" -b "$SRC_SCENE" --python-exit-code 1 \
      --python "$LOD_TOOL/scripts/build_reduced_blend.py" -- "$L0" "$EB_LOD0_ERROR" "${EB_LOD0_MIN_TRIS:-2000}"
    require_file "$L0" "LOD0 scene"
    done_stage lod0 "$K_L0"
  fi
  SRC_SCENE="$L0"
fi
# LM_SPACE_PACKER=glim: UDIM tiles by GLIM's packer (pipeline/glim_tile_pack.py); another packer is another cache entry (default uvpm keeps its key)
SU_EXTRA=()
if [ "${LM_SPACE_PACKER:-uvpm}" = glim ]; then          # GLIM 전용 키 재료: 타일 수·해상도·여백과 실제 라이브러리 파일(경로에 공백이 있어도 한 덩어리)
  SU_EXTRA=("space_packer=glim $(code glim_tile_pack.py) ${LM_FLOOR_TILES:-3} ${LM_TILE:-1024} ${LM_SPACE_GAP_PX:-} ${LM_SPACE_EDGE_PX:-} ${LM_PAD_PX:-}"
            "${EB_GLIM_PACK_LIB:-/opt/glim/lib/libglim_pack.so}" "$(sha1sum "${EB_GLIM_PACK_LIB:-/opt/glim/lib/libglim_pack.so}" 2>/dev/null | cut -c1-12 || true)")
fi
K_SU=$(key "$SRC_SCENE" "$(code space_lm.py space_drop_flat.py ceiling_ties.py)" "${SU_EXTRA[@]}")
FURN_ENV=(env FURN_MODE=high LM_TILE=4096 LM_MAX_TILES=8 LM_NO_ORIENT=1 LM_PX_PER_CM=1.0 LM_MIN_TEXELS_PER_FACE=4
  # scene face budget (pipeline/furn_lm.py face_plan), 0 = off (default): part of the furn_unwrap cache key
  LM_FACE_BUDGET="${EB_FACE_BUDGET:-0}" LM_MIN_REPEAT_RATIO="${EB_MIN_REPEAT_RATIO:-0.04}"
  LM_MIN_SINGLE_RATIO="${EB_MIN_SINGLE_RATIO:-0.3}" LM_MIN_KEEP_FACES="${EB_MIN_KEEP_FACES:-1500}")
# material texture limit for the bakes (combined_setup.py), e.g. 512; OFF = full size
export LM_TEX_LIMIT="${EB_BAKE_TEX_LIMIT:-OFF}"
ALPHA_MODE="${EB_ALPHA_SHEET:-auto}"
# Cycles light paths for both bakes: scene (the blend's own values) or a preset of combined_setup.py (lp2)
export LM_LIGHT_PATHS="${EB_LIGHT_PATHS:-scene}"

# ---------------------------------------------------------------- space
if want space_unwrap && fresh space_unwrap "$K_SU" "$SW/space_unwrap.blend"; then
  if [ -n "${EB_SPACE_UNWRAP:-}" ]; then
    # the scene's own unwrap blend as input (the original EB_INPUT_BLEND is not available); LOD0 of it with EB_LOD0_ERROR
    require_file "$SRC_SCENE" "space unwrap blend (EB_SPACE_UNWRAP)"
    step space_unwrap cp "$SRC_SCENE" "$SW/space_unwrap.blend"
  else
    require_file "$SRC_SCENE" "input blend (EB_INPUT_BLEND)"
    step space_unwrap blender --python "$EB_PIPE/space_lm.py" -- unwrap "$SRC_SCENE" "$SW" "$SOUT" "$EB_SIMPLEBAKE_PARENT"
  fi
  step space_drop_flat blender --python "$EB_PIPE/space_drop_flat.py" -- "$SW/space_unwrap.blend"
  require_file "$SW/space_unwrap.blend" "space unwrap"
  done_stage space_unwrap "$K_SU"
fi
# EB_BLENDER_CHAIN=1 (default): the Blender scripts of the space / furniture prebake that only hand a blend to the next
# script run in ONE Blender (pipeline/blender_chain.py), so the in-between blends (space_bake_working, space_prebake_white,
# furniture_prebake, furniture_prebake_white) are neither written nor loaded again. 0 = one Blender per script (old path,
# old cache keys). eb-uv25 (4.1 M furniture triangles, ext4, 2026-12-08): space prebake 21.8 -> 8.8 s, furniture 46.2 -> 21.8 s,
# same blend content (meshes, UVs, attributes, materials, scene settings).
CHAIN="${EB_BLENDER_CHAIN:-1}"
CHAIN_KEY=()
if [ "$CHAIN" = 1 ]; then CHAIN_KEY=("chain $(sha1sum "$EB_PIPE/blender_chain.py" | cut -c1-16)"); fi   # not code(): no qa/ copy, its sha1sum fails under set -e
chain() { "$EB_BLENDER" -b --python-exit-code 1 --python "$EB_PIPE/blender_chain.py" -- "$@"; }
K_SP=$(key "$K_SU" "$SW/space_unwrap.blend" "$(code space_lm.py white_materials.py space_repack.py)" "$EB_SPACE_WHITE_GROUP" \
  "${EB_SPACE_PACK:-grid}" "${EB_SPACE_TEXEL_SCALE:-2.2}" "${EB_SPACE_WHITE_NO_AO:-0}" "${CHAIN_KEY[@]}")
export WHITE_NO_AO="${EB_SPACE_WHITE_NO_AO:-0}"         # 1: space BAKE_WHITE without the AO node (plain white), A/B test
# EB_SPACE_PACK=udim: space islands x EB_SPACE_TEXEL_SCALE over several 4096 tiles (pipeline/space_repack.py);
# the layout is saved once in space_uv_pack.npz and reused by the furniture prebake and space.glb
export SPACE_PACK="${EB_SPACE_PACK:-grid}" SPACE_TEXEL_SCALE="${EB_SPACE_TEXEL_SCALE:-2.2}" SPACE_UV_CACHE="$P/space_uv_pack.npz"
export ATLAS_INSET_PX="${EB_LM_UV_INSET_PX:-0}"           # qa/glb_atlas_check.py allows the web UV inset
if want space_prebake && fresh space_prebake "$K_SP" "$P/space_prebake_4k_white.blend"; then
  rm -f "$SPACE_UV_CACHE"
  if [ "$CHAIN" = 1 ]; then
    step space_prebake chain LM_PREBAKE_ONLY=1 "$EB_PIPE/space_lm.py" bake - "$SW" "$SOUT" "$EB_SIMPLEBAKE_PARENT" :: \
      "$EB_PIPE/white_materials.py" "$SW/space_bake_working.blend" "$P/space_prebake_white.blend" ${EB_SPACE_WHITE_GROUP:+"$EB_SPACE_WHITE_GROUP"} :: \
      "$EB_PIPE/space_repack.py" "$P/space_prebake_white.blend" "$P/space_prebake_4k_white.blend"
  else
  step space_prebake env LM_PREBAKE_ONLY=1 "$EB_BLENDER" -b --python-exit-code 1 --python "$EB_PIPE/space_lm.py" -- \
    bake - "$SW" "$SOUT" "$EB_SIMPLEBAKE_PARENT"
  step space_white blender --python "$EB_PIPE/white_materials.py" -- "$SW/space_bake_working.blend" "$P/space_prebake_white.blend" \
    ${EB_SPACE_WHITE_GROUP:+"$EB_SPACE_WHITE_GROUP"}
  step space_repack blender --python "$EB_PIPE/space_repack.py" -- "$P/space_prebake_white.blend" "$P/space_prebake_4k_white.blend"
  fi
  require_file "$P/space_prebake_4k_white.blend" "space prebake"
  done_stage space_prebake "$K_SP"
fi

# ---------------------------------------------------------------- furniture
K_FU=$(key "$K_SU" "$SW/space_unwrap.blend" "$(code furn_lm.py auto_chart.py orient_parts.py ceiling_ties.py)" "${FURN_ENV[*]}")
if want furn_unwrap && fresh furn_unwrap "$K_FU" "$FW/furn_unwrap_high.blend"; then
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
  done_stage furn_unwrap "$K_FU"
fi
K_RP=$(key "$K_FU" "$(code lm_repack.py)" "${EB_FURN_PX_PER_CM:-1.0}" "${EB_FURN_MAX_TILES:-4}" "${EB_FURN_MIN_ISLAND_PX:-6}" "${EB_FURN_MIN_SIDE_PX:-16}")
if want repack && fresh repack "$K_RP" "$FW/furn_unwrap_high_base.blend" "$FW/furn_unwrap_high.blend"; then
  cp "$FW/furn_unwrap_high.blend" "$FW/furn_unwrap_high_base.blend"
  # EB_FURN_PX_PER_CM / EB_FURN_MAX_TILES: furniture atlas texel density (UV3 scale only, UV2 kept) and page limit;
  # EB_FURN_MIN_ISLAND_PX: thin-part boost target, scale it with the density (6 x k) or boosted parts grow less than k
  step repack env LM_TILE=4096 LM_MAX_TILES="${EB_FURN_MAX_TILES:-4}" LM_PX_PER_CM="${EB_FURN_PX_PER_CM:-1.0}" \
    LM_MIN_ISLAND_PX="${EB_FURN_MIN_ISLAND_PX:-6}" LM_MIN_SIDE_PX="${EB_FURN_MIN_SIDE_PX:-16}" LM_MAX_BOOST=2 "$EB_BLENDER" -b --python-exit-code 1 \
    --python "$EB_PIPE/lm_repack.py" -- "$FW/furn_unwrap_high_base.blend" "$FW/furn_unwrap_high.blend"
  done_stage repack "$K_RP"
fi

# Heavy furniture (EB_PAGE_HEAVY_FACES, 8 M): pages bake with only their own faces + near casters (furniture_page.py).
# That loses far shadows and bounce: the 3.7 M-face house (no pre-bake reduction since 2026-11-26) came out ~10 %
# brighter with fewer dark texels than its full-scene bake, so only scenes too big for one bake use it.
FURNITURE_HEAVY=0
if [ -f "$FOUT/report_furn_unwrap_high.json" ]; then
  faces=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("faces_out", 0))' "$FOUT/report_furn_unwrap_high.json")
  if (( faces > ${EB_PAGE_HEAVY_FACES:-8000000} )); then
    FURNITURE_HEAVY=1
    : "${EB_PAGE_GROUPS:=auto:1}"
  fi
fi

# ---------------------------------------------------------------- bake engine
# EB_BAKE_ENGINE=glim: GLIM (Vulkan ray query, engines/glim, pipeline/glim_*.py) bakes space and furniture together in one
# GPU run instead of the two Cycles bakes. Cycles still orients the faces and bakes the opacity sheet (setup only).
# Furniture above EB_GLIM_MAX_FACES stays on the Cycles page workers; a failed GLIM step bakes again on Cycles (on_exit).
# GLIM needs a GPU with Vulkan ray query and, for its denoise, the OIDN library. Bake a 64x64 floor quad first (engines/glim/selftest,
# < 2 s) so a node without them fails here, before the web model and the prebake, not after them. It runs once the engine is decided
# (a furniture too heavy for GLIM bakes on Cycles and needs none of this).
glim_probe_run() {
  local out="$R/glim_probe"
  rm -rf "$out"; mkdir -p "$out"
  "$EB_GLIM_BIN" "$EB_REPO/engines/glim/selftest" "$out" > "$EB_LOG_DIR/glim_probe.out" 2>&1 || {
    tail -n 25 "$EB_LOG_DIR/glim_probe.out" | cut -c1-300; echo "glim-bake cannot bake on this GPU (see logs/glim_probe.log)" >&2; return 1; }
  [ -s "$out/Lightmap-0_Diffuse.exr" ] || { echo "glim-bake wrote no lightmap" >&2; return 1; }
  grep -E 'Using Vulkan Device|ray.?query|Open Image Denoise|OIDN' "$EB_LOG_DIR/glim_probe.out" | cut -c1-200 | head -6
  if [ "${EB_GLIM_DENOISE:-1}" = 1 ]; then
    grep -q 'loaded with device' "$EB_LOG_DIR/glim_probe.out" || { echo "OIDN (libOpenImageDenoise.so.2) did not load: the GLIM denoise would be skipped" >&2; return 1; }
  fi
}
USE_GLIM=0
if [ "${EB_BAKE_ENGINE:-cycles}" = glim ]; then
  # The Cycles page split (FURNITURE_HEAVY, > EB_PAGE_HEAVY_FACES) exists for Cycles' memory. GLIM bakes the whole scene in
  # one GPU run (eb-uv25, 3.85 M triangles: 2.5 GB VRAM, 7.5 GB host for the export), and its setup is the same Cycles
  # orient + opacity run the page path starts with, so a heavy scene stays on GLIM up to EB_GLIM_MAX_FACES
  # (a heavy office scene, 2026-12-10: 3069 s Cycles page bake). Above it, or if a GLIM step fails, Cycles bakes it (on_exit).
  if [ "$FURNITURE_HEAVY" = 1 ] && (( ${faces:-0} > ${EB_GLIM_MAX_FACES:-15000000} )); then
    echo "$(date -Is) EB_BAKE_ENGINE=glim, but the furniture has ${faces} faces (> ${EB_GLIM_MAX_FACES:-15000000}): Cycles page bake" | tee -a "$EB_LOG_DIR/pipeline.log"
  else
    USE_GLIM=1
    if [ "$FURNITURE_HEAVY" = 1 ]; then
      echo "$(date -Is) heavy furniture (${faces} faces) baked in one GLIM run" | tee -a "$EB_LOG_DIR/pipeline.log"
    fi
  fi
fi
export EB_BAKE_ENGINE_USED=cycles
GLIM_KEY_WG=() GLIM_KEY_DN=()      # extra key material of the web / denoise stages: only GLIM adds any, so the Cycles keys stay as they were
# baked sheet size per object (UV inset of the web models follows it); Cycles bakes at EB_TILE_PX
INSET_SPACE_PX="$EB_TILE_PX" INSET_FURN_PX="$EB_TILE_PX"
GLIM_SPACE_PX="${EB_GLIM_SPACE_PX:-${EB_GLIM_PX:-$EB_TILE_PX}}" GLIM_FURN_PX="${EB_GLIM_FURN_PX:-${EB_GLIM_PX:-$EB_TILE_PX}}"
if [ "$USE_GLIM" = 1 ]; then
  EB_BAKE_ENGINE_USED=glim
  GLIM_KEY_WG=("glim $INSET_SPACE_PX $INSET_FURN_PX") GLIM_KEY_DN=("glim ${EB_GLIM_DENOISE:-1}")
  # the numbers go into JSON for glim_export.py: refuse bad values before any result is erased
  [[ "${EB_GLIM_SAMPLES:-32}" =~ ^[1-9][0-9]*$ ]] || die "EB_GLIM_SAMPLES must be a positive integer, got '${EB_GLIM_SAMPLES}'"
  [[ "${EB_GLIM_CLAMP:-25}" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "EB_GLIM_CLAMP must be a number (0 = no clamp), got '${EB_GLIM_CLAMP}'"
  [[ "$GLIM_SPACE_PX $GLIM_FURN_PX" =~ ^[1-9][0-9]*\ [1-9][0-9]*$ ]] || die "EB_GLIM_SPACE_PX / EB_GLIM_FURN_PX must be positive integers"
  if want bake_space || want bake_furniture; then
    require_file "${EB_GLIM_BIN:-}" "glim-bake (EB_GLIM_BIN)"
    step glim_probe glim_probe_run
  fi
  INSET_SPACE_PX="$GLIM_SPACE_PX" INSET_FURN_PX="$GLIM_FURN_PX"
  # GLIM already denoises (OIDN RTLightmap) and fixes seams, so the island smoothing of the Cycles noise is off unless asked
  export EB_ISLAND_SMOOTH="${EB_GLIM_ISLAND_SMOOTH:-0}"
fi
# the web UV inset is in texels of the baked furniture sheet: qa/glb_atlas_check.py and the instanced furniture (furn_inst.py)
# must use the same sheet size, or a 2048 GLIM sheet's inset (4 px = 0.002 UV) reads as an atlas mismatch (dev 2026-12-08)
export ATLAS_TILE_PX="$INSET_FURN_PX"

# ---------------------------------------------------------------- web GLB while the GPU bakes
# furn_web.py needs only the repacked unwrap blend (geometry, atlas UV, PBR materials) and the
# viewer base; the Combined path has no per-pass maps in <furn_out>. So the GLB, the manifest
# and (EB_WEB_EARLY_OPT=1) the meshopt geometry + material KTX2 are made on the CPU during the
# GPU bake; only the lightmap sheets wait for the bake.
SCENE_WEB="${EB_WEB_SPACE_FROM_SCENE:-0}"
if [ -z "${EB_SPACE_UNWRAP:-}" ]; then SCENE_WEB="${EB_WEB_SPACE_FROM_SCENE:-1}"; fi
web_prepare() {
  local packed_space=""
  if [ "$SCENE_WEB" = 1 ]; then
    require_file "$EB_WEB_BASE/lut/luts.json" "viewer color LUT"
    rsync -a "$EB_WEB_BASE/lut/" "$WEB/lut/"
    packed_space="$P/space_prebake_4k_white.blend"
    require_file "$packed_space" "packed space lightmap UVs"
  else
  require_file "$EB_WEB_BASE/manifest.json" "web base (EB_WEB_BASE)"
  rsync -a --delete --exclude glbtest --exclude plannertest --exclude lm_fast --exclude lmc --exclude 'furniture*.glb' \
    --exclude '*_before*' --exclude 'debug_*' --exclude bake_status.json "$EB_WEB_BASE/" "$WEB/"
  fi
  cp "$EB_REPO/web/index.html" "$WEB/index.html"
  if [ "$SCENE_WEB" = 0 ] && [ "$SPACE_PACK" = udim ]; then                        # space.glb / manifest: one mesh per space lightmap tile
    step space_glb_udim python3 "$EB_PIPE/space_glb_udim.py" "$WEB" "$SPACE_UV_CACHE"
  fi
  mkdir -p "$WEB/lmc"; find "$WEB/lmc" -type f -delete    # sheets of an earlier bake never mix in
  step web_glb env FURN_MODE=high WEB_PACKED_SPACE="$packed_space" EB_TILE_PX="$INSET_FURN_PX" "$EB_BLENDER" -b --python-exit-code 1 --python "$EB_PIPE/furn_web.py" -- "$FW" "$FOUT" "$SOUT" "$WEB"
  if [ "${EB_LM_UV_INSET_PX:-0}" != 0 ]; then
    step space_uv_inset python3 "$EB_PIPE/lm_uv_inset.py" "$WEB/space.glb" "$EB_LM_UV_INSET_PX" "$INSET_SPACE_PX"
    step furn_uv_inset python3 "$EB_PIPE/lm_uv_inset.py" "$WEB/furniture_high.glb" "$EB_LM_UV_INSET_PX" "$INSET_FURN_PX"
  fi
  step web_manifest python3 "$EB_PIPE/web_manifest_combined.py" "$WEB" "$EB_FURN_SAMPLES" "$EB_SPACE_SAMPLES"
  if [ "${EB_WEB_EARLY_OPT:-1}" = 1 ]; then
    step web_opt_early env EB_WEBOPT_TOOLS="$EB_WEBOPT_TOOLS" WEB_ASSET_STORE="$EB_WEB_ASSET_STORE" python3 "$EB_PIPE/web_opt.py" "$WEB"
  fi
  done_stage web_prepare "$K_WG"
}
K_WG=$(key "$K_RP" "$K_SP" "$(code furn_web.py color_eval.py furn_inst.py furn_far.py web_manifest_combined.py web_opt.py furn_lod.py space_glb_udim.py lm_uv_inset.py)" "${EB_FURN_INSTANCE:-1}" "${EB_FURN_INSTANCE_PICK:-}" "${EB_FURN_LOD:-1}" "$SCENE_WEB" "$EB_WEB_BASE/lut/luts.json" "$EB_WEB_BASE/manifest.json" "$EB_REPO/web/index.html" "${EB_LM_UV_INSET_PX:-0}" "${GLIM_KEY_WG[@]}")
WEBPREP_PID=""
if want web && fresh web_prepare "$K_WG" "$WEB/furniture_high.glb" "$WEB/manifest.json"; then
  # GLIM: the bake no longer holds the CPU and most of the memory for minutes (Cycles did), so the web GLB, the meshopt
  # geometry and the material KTX2 run next to it whatever EB_WEB_EARLY says, up to EB_GLIM_WEB_EARLY_FACES furniture faces
  # (dev YZxm 2026-12-08: web_glb + web_opt_early 76 s ran before the GLIM stages, the editor showed 'waiting' meanwhile)
  WEB_EARLY="${EB_WEB_EARLY:-1}"
  if [ "$USE_GLIM" = 1 ] && [ "${faces:-0}" -le "${EB_GLIM_WEB_EARLY_FACES:-2000000}" ]; then WEB_EARLY=1; fi
  if [ "$WEB_EARLY" = 1 ] && { want bake_space || want bake_furniture; }; then
    web_prepare & WEBPREP_PID=$!
    echo "$(date -Is) web GLB started next to the bake (pid $WEBPREP_PID)" | tee -a "$EB_LOG_DIR/pipeline.log"
  else
    web_prepare
  fi
fi

K_FP=$(key "$K_RP" "$K_SP" "$(code furn_lm.py white_materials.py normals_fix.py space_repack.py)" "${CHAIN_KEY[@]}")
if want furn_prebake && fresh furn_prebake "$K_FP" "$P/furniture_prebake_nf.blend"; then
  if [ "$CHAIN" = 1 ]; then
    step furn_prebake chain FURN_MODE=high LM_TILE=4096 LM_SAVE_PREBAKE="$P/furniture_prebake.blend" LM_PREBAKE_ONLY=1 \
      "$EB_PIPE/furn_lm.py" bake "$SW" "$FW" "$FOUT" "$EB_SIMPLEBAKE_PARENT" "$POLICY" :: \
      "$EB_PIPE/white_materials.py" "$P/furniture_prebake.blend" "$P/furniture_prebake_white.blend" :: \
      LM_SMART_NORMALS=0 "$EB_PIPE/normals_fix.py" "$P/furniture_prebake_white.blend" "$P/furniture_prebake_nf.blend" x :: \
      "$EB_PIPE/space_repack.py" "$P/furniture_prebake_nf.blend" "$P/furniture_prebake_nf.blend"
  else
  step furn_prebake env FURN_MODE=high LM_TILE=4096 LM_SAVE_PREBAKE="$P/furniture_prebake.blend" LM_PREBAKE_ONLY=1 \
    "$EB_BLENDER" -b --python-exit-code 1 --python "$EB_PIPE/furn_lm.py" -- bake "$SW" "$FW" "$FOUT" "$EB_SIMPLEBAKE_PARENT" "$POLICY"
  step furn_white blender --python "$EB_PIPE/white_materials.py" -- "$P/furniture_prebake.blend" "$P/furniture_prebake_white.blend"
  step furn_normals env LM_SMART_NORMALS=0 "$EB_BLENDER" -b --python-exit-code 1 --python "$EB_PIPE/normals_fix.py" -- \
    "$P/furniture_prebake_white.blend" "$P/furniture_prebake_nf.blend" x
  step furn_space_repack blender --python "$EB_PIPE/space_repack.py" -- "$P/furniture_prebake_nf.blend" "$P/furniture_prebake_nf.blend"
  fi
  rm -f "$P"/*.blend1
  done_stage furn_prebake "$K_FP"
fi

# ---------------------------------------------------------------- Combined bake (GPU monitor + Cycles debug log)
bake_progress() {
  if [ -n "${BAKE_PROGRESS_FILE:-}" ]; then
    python3 "$EB_PIPE/bake_progress.py" "$@" || true
  fi
}
bake_obj() {  # <tag> <in.blend> <out.blend> <object> <samples> [extra env...]   (runs inside step: check every exit code)
  local tag="$1" in="$2" out="$3" obj="$4" spp="$5"; shift 5
  local mlog="$EB_LOG_DIR/bake_$tag.gpu.csv" blog="$EB_LOG_DIR/bake_$tag.blender.log" rc=0 defer_readback=0
  if want post; then defer_readback=1; fi
  "$EB_REPO/lib/gpu_monitor.sh" "$mlog" 9>&- &
  local mp=$!
  env LM_SAMPLES="$spp" LM_NO_SOLVER=1 LM_DEFER_READBACK="$defer_readback" "$@" "$EB_BLENDER" -b --debug-cycles --python-exit-code 1 \
    --python "$EB_PIPE/combined_setup.py" -- "$in" "$out" "$obj" "$EB_TILE_PX" "$RAW" > "$blog" 2>&1 || rc=$?
  kill "$mp" 2>/dev/null; wait "$mp" 2>/dev/null
  grep -E '^(DEVICE|BAKE_DEVICE|SOLVER_OFF|ORIENT|SETUP|BAKED|BAKE_GROUP|BAKE_PAGE_FACES|BAKE_SHARED_CASTERS|TWO_SIDED|ALPHA_SHEET|LIGHT_PATHS|TOTAL|PHASE_END)|Traceback|Error' "$blog" | cut -c1-600
  if [ $rc -ne 0 ]; then tail -30 "$blog"; return $rc; fi
  python3 "$EB_QA/bake_timing.py" "$blog" "$mlog" "$QAD/bake_timing_$tag.json"
}
# Page split (EB_PAGE_GROUPS="1001,1004 1002,1003", off by default: production has one GPU):
# One setup prepares orientation and opacity. A serial GPU reuses the same geometry across
# successive groups; multi-GPU jobs keep the per-group GPU assignment.
bake_pages() {
  local spp="$1" in="$P/furniture_prebake_in.blend" setup="$P/furniture_prebake_combined.blend" k=0 pids=() rc=0
  if [ "${EB_STAGE_CACHE:-1}" != 1 ] || ! page_state check-setup; then
    rm -f "$PAGE_STATE/setup.json" "$RAW"/Furniture_High_combined.*.exr "$RAW"/Furniture_High_alpha.*.png || return $?
    bake_obj furniture_setup "$in" "$setup" Furniture_High "$spp" LM_SKIP_COMBINED=1 LM_ORIENT=1 LM_PROBE_PX=512 LM_ALPHA_SHEET="$ALPHA_MODE" || return $?
    page_state save-setup || return $?
  fi
  local -a gpus
  IFS=',' read -ra gpus <<< "${EB_GPU_IDS:-0}"
  local groups="$EB_PAGE_GROUPS"
  local parallel="${EB_PAGE_PARALLEL:-0}"
  if [ "$FURNITURE_HEAVY" = 1 ]; then
    groups=auto:1
    parallel=0
  fi
  if [[ "$groups" == auto:* ]]; then   # auto:N = the atlas pages of this scene, N per worker (any floorplan)
    groups=$(python3 - "$EB_LOG_DIR/bake_furniture_setup.blender.log" "${groups#auto:}" <<'PY'
import json, re, sys
line = next(l for l in open(sys.argv[1], errors='replace') if l.startswith('PHASE_END setup'))
info = json.loads(re.search(r'\{.*\}', line).group())
tiles, n = info['tiles'], int(sys.argv[2])
print(' '.join(','.join(map(str, tiles[i:i + n])) for i in range(0, len(tiles), n)))
PY
) || return $?
    echo "$(date -Is) page groups: $groups" | tee -a "$EB_LOG_DIR/pipeline.log"
  fi
  local -a page_groups
  read -ra page_groups <<< "${groups//$'\n'/ }"
  (( ${#page_groups[@]} )) || { echo 'Empty furniture page list' >&2; return 1; }
  local remaining
  remaining=$(page_state pending "${page_groups[@]}") || return $?
  bake_progress furniture pages "${page_groups[*]}" "$remaining"
  echo "Furniture page groups to bake: ${remaining:-none}"
  local batch_size=1
  # Reuse the loaded scene and the flipped mesh. Each bake call still holds one group of tiles.
  # Periodically exit Blender to bound its allocator's high-water mark on large floorplans.
  if [ "$parallel" = 0 ] && [ "${#gpus[@]}" = 1 ]; then
    if [ "$FURNITURE_HEAVY" = 1 ]; then batch_size=2; else batch_size=4; fi
  fi
  while (( k < ${#page_groups[@]} )); do
    local span=("${page_groups[@]:k:batch_size}") batch=() group
    for group in "${span[@]}"; do
      [[ " $remaining " == *" $group "* ]] && batch+=("$group")
    done
    if (( ! ${#batch[@]} )); then k=$((k + ${#span[@]})); continue; fi
    local gid="${gpus[$((k % ${#gpus[@]}))]}"
    mkdir -p "$P/pages/w$k" || return $?
    local args=("furniture_page$k" "$setup" "$P/pages/w$k/unsaved.blend" Furniture_High "$spp"
      LM_PAGE_CHECKPOINT="$PAGE_STATE" LM_PAGE_KEY="$K_BF" LM_TILES="${batch[*]}" LM_NO_SAVE=1
      LM_TWO_SIDED=sheet LM_ALPHA_SHEET=0 LM_GPU_IDS="$gid" LM_PAGE_HEAVY_FACES="${EB_PAGE_HEAVY_FACES:-8000000}"
      LM_FURN_ITEM_REPORT="$FOUT/report_furn_items_high.json")
    if [ "$parallel" = 1 ]; then
      bake_obj "${args[@]}" & pids+=($!)
    elif bake_obj "${args[@]}"; then
      :
    else
      rc=$?
      if [ "$FURNITURE_HEAVY" != 1 ] || [ "${#batch[@]}" -lt 2 ] ||
         { [ "$rc" -ne 137 ] && ! grep -Eqi 'out of memory|std::bad_alloc|MemoryError' "$EB_LOG_DIR/bake_furniture_page$k.blender.log"; }; then
        return "$rc"
      fi
      # A batch can save its first page before running out of memory on the next one.
      local retry_pages retry_index=0
      retry_pages=$(page_state pending "${batch[@]}") || return $?
      echo "Furniture batch hit its memory limit; retrying each unfinished page: $retry_pages"
      local -a unfinished
      read -ra unfinished <<< "$retry_pages"
      for group in "${unfinished[@]}"; do
        bake_obj "furniture_page${k}_retry$retry_index" "${args[@]:1}" LM_TILES="$group" || return $?
        retry_index=$((retry_index + 1))
      done
      rc=0
    fi
    k=$((k + ${#span[@]}))
  done
  for p in "${pids[@]}"; do wait "$p" || rc=$?; done
  (( rc == 0 )) || return "$rc"
  page_state save-complete "${page_groups[@]}"
}
PAGE_STATE="$SK/furniture_pages"
page_state() {
  python3 "$EB_PIPE/page_checkpoint.py" "$1" "$PAGE_STATE" "$K_BF" "$P/furniture_prebake_nf.blend" \
    "$P/furniture_prebake_combined.blend" "$RAW" "$EB_LOG_DIR/bake_furniture_setup.blender.log" "${@:2}"
}
K_BS=$(key "$K_SP" "$(code combined_setup.py)" "$EB_SPACE_SAMPLES" "$EB_DEVICE" "$EB_TILE_PX" "$LM_LIGHT_PATHS")
K_BF=$(key "$K_FP" "$(code combined_setup.py orient_probe.py orient_parts.py page_checkpoint.py furniture_page.py)" "$EB_FURN_SAMPLES" "$EB_DEVICE" "$EB_TILE_PX" "$ALPHA_MODE" "${EB_PAGE_GROUPS:-}" "$LM_LIGHT_PATHS" "$LM_TEX_LIMIT" \
  "$EB_BLENDER" "${LM_PROBE_LIGHT_PATHS:-scene}" "${LM_PROBE_BACK_FACES:-2000000}" "${LM_ALPHA_TILES_PER_BAKE:-2}" \
  "${EB_PAGE_HEAVY_FACES:-8000000}" "${EB_GPU_IDS:-0}" "$FOUT/report_furn_items_high.json")
if [ "$USE_GLIM" = 1 ]; then
  [ "${EB_GLIM_DENOISE:-1}" = 1 ] && GLIM_DENOISE=true || GLIM_DENOISE=false
  GLIM_KEY="glim $(code glim_export.py glim_build.py glim_raster.py glim_run.py glim_calibration.json) $(sha1sum "$EB_GLIM_BIN" 2>/dev/null | cut -c1-12 || true) ${EB_GLIM_SAMPLES:-32} ${EB_GLIM_CLAMP:-25} $GLIM_DENOISE $GLIM_SPACE_PX $GLIM_FURN_PX ${EB_GLIM_WHITE_GAIN:-0.962} ${EB_GLIM_WORLD_PANO:-2048} ${EB_ISLAND_SMOOTH:-0} export_fast=${EB_GLIM_EXPORT_FAST:-1} export_mode=${EB_GLIM_EXPORT:-cache}"
  K_BS=$(key "$K_BS" "$GLIM_KEY")
  K_BF=$(key "$K_BF" "$GLIM_KEY")
fi
is_cached() {  # <stage> <key> <outputs...>: true = last run had this key and its outputs exist (no log)
  local s="$1" k="$2"; shift 2
  [ "${EB_STAGE_CACHE:-1}" = 1 ] && [ "$(cat "$SK/$s" 2>/dev/null)" = "$k" ] || return 1
  local f; for f in "$@"; do [ -e "$f" ] || return 1; done
}
# Both bakes cached (identical scene): keep the status the last run reached instead of going back to baking.
BAKES_CACHED=0
furniture_complete=1
if [ "$USE_GLIM" != 1 ] && [ -n "${EB_PAGE_GROUPS:-}" ] && ! page_state check-complete; then furniture_complete=0; fi
is_cached bake_space "$K_BS" "$RAW/Space_Lightmap_combined.1001.exr" \
  && is_cached bake_furniture "$K_BF" "$RAW/Furniture_High_combined.1001.exr" "$P/furniture_prebake_combined.blend" \
  && [ "$furniture_complete" = 1 ] && BAKES_CACHED=1
if { want bake_space || want bake_furniture; } && [ -f "$FW/furn_unwrap_high.blend" ] && [ "$BAKES_CACHED" = 0 ]; then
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
# GLIM: one run bakes every space and furniture tile (the bounce reads the other group's lightmap, so they cannot be split).
glim_bake_run() {
  "$EB_REPO/lib/gpu_monitor.sh" "$EB_LOG_DIR/bake_glim.gpu.csv" 9>&- &
  local mp=$! rc=0
  python3 "$EB_PIPE/glim_run.py" --scene "$R/glim/scene" --out "$R/glim/out" --raw "$RAW" --bin "$EB_GLIM_BIN" \
    --log "$EB_LOG_DIR/glim_bake.out" --report "$QAD/glim_report.json" || rc=$?
  kill "$mp" 2>/dev/null; wait "$mp" 2>/dev/null
  return $rc
}
if [ "$USE_GLIM" = 1 ]; then
  if { want bake_space || want bake_furniture; } && fresh bake_furniture "$K_BF" "$RAW/Furniture_High_combined.1001.exr" \
       "$RAW/Space_Lightmap_combined.1001.exr" "$P/furniture_prebake_combined.blend"; then
    bake_progress space running
    bake_progress furniture running
    rm -rf "$R/glim"; mkdir -p "$R/glim"
    rm -f "$SK/bake_space" "$SK/bake_furniture" "$PAGE_STATE/setup.json" "$PAGE_STATE/complete.json"
    rm -f "$RAW"/Space_Lightmap_combined.*.exr "$RAW"/Furniture_High_combined.*.exr "$RAW"/Furniture_High_alpha.*.png
    ln -sf "$P/furniture_prebake_nf.blend" "$P/furniture_prebake_in.blend"
    # Cycles setup only (LM_SKIP_COMBINED): orient inside-out faces, mark open sheets (lm_sheet), bake the opacity sheet
    step glim_setup bake_obj furniture_setup "$P/furniture_prebake_in.blend" "$P/furniture_prebake_combined.blend" Furniture_High \
      "$EB_FURN_SAMPLES" LM_SKIP_COMBINED=1 LM_ORIENT=1 LM_PROBE_PX=512 LM_ALPHA_SHEET="$ALPHA_MODE"
    if [ "${EB_ISLAND_SMOOTH:-0}" = space ] || [ "${EB_ISLAND_SMOOTH:-0}" = all ]; then     # island_smooth reads this blend
      ln -sf "$P/space_prebake_4k_white.blend" "$P/space_prebake_in.blend"
      step glim_setup_space bake_obj space_setup "$P/space_prebake_in.blend" "$P/space_prebake_combined.blend" Space_Lightmap \
        "$EB_SPACE_SAMPLES" LM_SKIP_COMBINED=1 LM_ALPHA_SHEET=0
    fi
    GLIM_SAMPLES="${EB_GLIM_SAMPLES:-32}"
    # EB_GLIM_EXPORT=cache (default): Blender writes only the mesh arrays to a cache; pipeline/glim_build.py (no Blender) builds
    # meshes.bin in a second process while Blender renders the sky. EB_GLIM_EXPORT=blender: everything inside Blender, as before.
    # Output is byte-identical.
    GLIM_EXPORT_OPTS=()
    [ "${EB_GLIM_EXPORT:-cache}" = cache ] && GLIM_EXPORT_OPTS=(--mesh-cache "$R/glim/mesh_cache")
    step glim_export "$EB_BLENDER" -b --python-exit-code 1 "$P/furniture_prebake_combined.blend" --python "$EB_PIPE/glim_export.py" -- \
      "${GLIM_EXPORT_OPTS[@]}" --out "$R/glim/scene" --uv SimpleBake --res "$GLIM_FURN_PX" --res-prefix "S=$GLIM_SPACE_PX,F=$GLIM_FURN_PX" \
      --group-tag Space_Lightmap=S,Furniture_High=F --world-pano "${EB_GLIM_WORLD_PANO:-2048}" --white-gain "${EB_GLIM_WHITE_GAIN:-0.962}" \
      --alpha-sheet "$RAW/Furniture_High_alpha.{tile}.png" \
      --config "{\"direct_light_samples\":$GLIM_SAMPLES,\"indirect_samples\":$GLIM_SAMPLES,\"direct_emission_samples\":$GLIM_SAMPLES,\"indirect_clamp\":${EB_GLIM_CLAMP:-25}}" \
      --group-opts "{\"denoise\":$GLIM_DENOISE,\"fix_seams\":true}"
    rm -rf "$R/glim/mesh_cache"                         # the mesh cache is as large as meshes.bin: not needed after the export
    step glim_bake glim_bake_run
    echo "$GLIM_DENOISE" > "$R/glim/denoised"             # what this bake really did: a later `--from denoise` run trusts this, not today's setting
    done_stage bake_space "$K_BS"
    done_stage bake_furniture "$K_BF"
  fi
  if want bake_space; then bake_progress space done; fi
else
if want bake_space && fresh bake_space "$K_BS" "$RAW/Space_Lightmap_combined.1001.exr"; then
  bake_progress space running
  ln -sf "$P/space_prebake_4k_white.blend" "$P/space_prebake_in.blend"
  rm -f "$RAW"/Space_Lightmap_combined.*.exr      # new files: never write through a hard link of another run
  step bake_space bake_obj space "$P/space_prebake_in.blend" "$P/space_prebake_combined.blend" Space_Lightmap "$EB_SPACE_SAMPLES" LM_ALPHA_SHEET=0
  done_stage bake_space "$K_BS"
fi
if want bake_space; then bake_progress space done; fi
if want bake_furniture && { [ "$furniture_complete" = 0 ] || fresh bake_furniture "$K_BF" "$RAW/Furniture_High_combined.1001.exr" "$P/furniture_prebake_combined.blend"; }; then
  bake_progress furniture running
  rm -f "$SK/bake_furniture" "$PAGE_STATE/complete.json"
  ln -sf "$P/furniture_prebake_nf.blend" "$P/furniture_prebake_in.blend"
  if [ -n "${EB_PAGE_GROUPS:-}" ]; then
    step bake_furniture bake_pages "$EB_FURN_SAMPLES"
  else
    rm -f "$PAGE_STATE/setup.json" "$RAW"/Furniture_High_combined.*.exr "$RAW"/Furniture_High_alpha.*.png
    step bake_furniture bake_obj furniture "$P/furniture_prebake_in.blend" "$P/furniture_prebake_combined.blend" Furniture_High \
      "$EB_FURN_SAMPLES" LM_ORIENT=1 LM_PROBE_PX=512 LM_TWO_SIDED=sheet LM_ALPHA_SHEET="$ALPHA_MODE"
  fi
  done_stage bake_furniture "$K_BF"
fi
fi
if want bake_furniture; then bake_progress furniture done; fi
bake_progress finalize running

# ---------------------------------------------------------------- fill, denoise, PNG (one process per sheet)
par() {  # run the given commands (one per argument, bash -c strings) side by side, fail if any fails
  # EB_PAR_MAX: at most this many at once (0 = all; many atlas pages x one Blender each can exhaust RAM)
  local pids=() rc=0 c
  for c in "$@"; do
    if [ "${EB_PAR_MAX:-0}" -gt 0 ]; then
      while [ "$(jobs -rp | wc -l)" -ge "$EB_PAR_MAX" ]; do wait -n || rc=$?; done
    fi
    bash -c "$c" & pids+=($!)
  done
  for c in "${pids[@]}"; do wait "$c" 2>/dev/null || { s=$?; [ $s -ne 127 ] && rc=$s; }; done
  return $rc
}
# EB_FURN_LM_ZERO: LM_ZERO of the furniture sheets only (default: EB_LM_ZERO, i.e. keep). classify fills the solid
# zero areas from their neighbours: it helped beds / blankets that turned black when zoomed out (office sheet 1001:
# 51 % of the written texels at 0, mip 4 darkened), but with 1-bounce light (lp1) the real dark areas under tables
# are solid zeros too, and filling them from far texels left coloured streaks and blotches (user review 2026-11-25,
# office meeting room 2). Off by default; the earlier bake look is the reference.
K_PO=$(key "$K_BS" "$K_BF" "$(code combined_post.py texel_flood.py)" "${EB_LM_ZERO:-fill}" "${EB_FURN_LM_ZERO:-${EB_LM_ZERO:-fill}}" "${EB_LM_FILL_SRC:-raw}" "${EB_LM_EDGE_LEAK:-0}" \
  $([ "$USE_GLIM" = 1 ] && echo "post_runner=$(post_runner | tr -d "' ")"))
if want post && fresh post "$K_PO" "$POST/Space_Lightmap_combined.1001.exr"; then
  rm -f "$POST"/*.exr "$POST"/*_post_stats*.json
  # A/B switches of the fill (pipeline/combined_post.py): EB_LM_ZERO, EB_FURN_LM_ZERO, EB_LM_FILL_SRC, EB_LM_EDGE_LEAK
  export LM_ZERO="${EB_LM_ZERO:-fill}" LM_FILL_SRC="${EB_LM_FILL_SRC:-raw}" LM_EDGE_LEAK="${EB_LM_EDGE_LEAK:-0}"
  if [ "$USE_GLIM" = 1 ]; then export LM_ALPHA_COVERAGE=1; fi      # GLIM sheets always carry the coverage in alpha, even a fully covered one
  CMDS=(); PRUN="$(post_runner)"
  for t in $(ls "$RAW" | sed -nE 's/^Furniture_High_combined\.(10[0-2][0-9])\.exr$/\1/p'); do
    CMDS+=("LM_ZERO='${EB_FURN_LM_ZERO:-${EB_LM_ZERO:-fill}}' LM_POST_TILES=$t $PRUN '$EB_PIPE/combined_post.py' -- '$RAW' '$POST' Furniture_High_combined 3")
  done
  if [ "$PRUN" = "$(post_runner_blender)" ]; then
    CMDS+=("$PRUN '$EB_PIPE/combined_post.py' -- '$RAW' '$POST' Space_Lightmap_combined 3")
  else          # no Blender start-up to share: one process per space sheet too (the space sheets were the longest single process)
    for t in $(ls "$RAW" | sed -nE 's/^Space_Lightmap_combined\.(10[0-2][0-9])\.exr$/\1/p'); do
      CMDS+=("LM_POST_TILES=$t $PRUN '$EB_PIPE/combined_post.py' -- '$RAW' '$POST' Space_Lightmap_combined 3")
    done
  fi
  EB_PAR_MAX="$([ "$PRUN" = "$(post_runner_blender)" ] && echo "${EB_PAR_MAX:-0}" || echo "${EB_POST_PAR:-6}")" step post par "${CMDS[@]}"
  done_stage post "$K_PO"
fi
K_DN=$(key "$K_PO" "$(code gpu_dn_win.py oidn_rtlm.py exr_to_agx_png.py island_smooth.py island_rim.py texel_flood.py comp_denoise.py)" "$EB_REPO/assets/comp_denoise.blend" "$EB_DENOISE_DEVICE" "$EB_DENOISE_BLENDER" \
  "${EB_DENOISE_FILTER:-rt}" "${COMP_DEVICE:-CPU}" "${EB_ISLAND_SMOOTH:-0}" "${EB_ISM_MODE:-noisy}" "${EB_ISM_SIGMA:-2}" "${EB_ISM_RANGE:-0}" \
  "${EB_ISM_T0:-0.02}" "${EB_ISM_T1:-0.06}" "${EB_FURN_ISM_MODE:-}" "${EB_ISM_SEAM:-0}" \
  "${EB_ISM_SELECT:-all}" "${EB_ISM_NARROW_PX:-6}" "${EB_ISM_EDGE_LOG:-0}" "${EB_OIDN_DEVICE:-cpu}" "${GLIM_KEY_DN[@]}")
if want denoise && fresh denoise "$K_DN" "$PNG/Space_Lightmap_combined.1001.png"; then
  rm -f "$DN"/*.exr "$PNG"/*.png
  cp "$POST"/*.exr "$DN/"
  ls "$DN"/*.exr > "$DN/list.txt"
  if [ "$USE_GLIM" = 1 ] && [ "$(cat "$R/glim/denoised" 2>/dev/null)" = true ]; then        # GLIM denoised each sheet itself (OIDN RTLightmap)
    echo "$(date -Is) denoise: done by GLIM, sheets copied as they are" | tee -a "$EB_LOG_DIR/pipeline.log"
  elif [ "${EB_DENOISE_FILTER:-rt}" = comp ]; then        # compositor graph of assets/comp_denoise.blend (Denoise + masked blur)
    mapfile -t EXRS < "$DN/list.txt"
    step denoise env COMP_DENOISE_DEVICE="$EB_DENOISE_DEVICE" \
      "$EB_BLENDER" -b --factory-startup --python-exit-code 1 --python "$EB_PIPE/comp_denoise.py" -- \
      "$EB_REPO/assets/comp_denoise.blend" "${EXRS[@]}"
  elif [ "${EB_DENOISE_FILTER:-rt}" = rtlm ]; then        # OIDN RTLightmap (lightmap model), OIDN CLI on the CPU
    require_file "${EB_OIDN:-}" "oidnDenoise (EB_OIDN) for EB_DENOISE_FILTER=rtlm"
    mapfile -t EXRS < "$DN/list.txt"
    step denoise env OIDN_DEVICE="${EB_OIDN_DEVICE:-cpu}" "$EB_BLENDER" -b --factory-startup --python-exit-code 1 --python "$EB_PIPE/oidn_rtlm.py" -- "$EB_OIDN" "${EXRS[@]}"
  elif is_windows_exe "$EB_DENOISE_BLENDER"; then        # WSL -> Windows Blender (GPU compositor): Windows paths
    while read -r f; do to_windows "$f"; done < "$DN/list.txt" > "$DN/list_win.txt"
    step denoise "$EB_DENOISE_BLENDER" -b --factory-startup --python-exit-code 1 --python "$(to_windows "$EB_PIPE/gpu_dn_win.py")" -- \
      "$EB_DENOISE_DEVICE" "@$(to_windows "$DN/list_win.txt")"
  else
    step denoise "$EB_DENOISE_BLENDER" -b --factory-startup --python-exit-code 1 --python "$EB_PIPE/gpu_dn_win.py" -- \
      "$EB_DENOISE_DEVICE" "@$DN/list.txt"
  fi
  # EB_ISLAND_SMOOTH: same-UV-island post blur of the denoised sheets (pipeline/island_smooth.py)
  #   space = space sheet only, furniture = furniture sheets only, all = space and furniture; EB_ISM_MODE / EB_ISM_SIGMA / EB_ISM_RANGE pass through
  ISM_ENV=(env ISM_IDS_CACHE="$R/ism_ids" ISM_MODE="${EB_ISM_MODE:-noisy}" ISM_SIGMA="${EB_ISM_SIGMA:-2}" ISM_RANGE="${EB_ISM_RANGE:-0}"
           ISM_T0="${EB_ISM_T0:-0.02}" ISM_T1="${EB_ISM_T1:-0.06}" ISM_SELECT="${EB_ISM_SELECT:-all}" ISM_NARROW_PX="${EB_ISM_NARROW_PX:-6}"
           ISM_EDGE_LOG="${EB_ISM_EDGE_LOG:-0}")
  if [ "${EB_ISLAND_SMOOTH:-0}" = space ] || [ "${EB_ISLAND_SMOOTH:-0}" = all ]; then
    step island_smooth "${ISM_ENV[@]}" "$EB_BLENDER" -b --python-exit-code 1 "$P/space_prebake_combined.blend" --python "$EB_PIPE/island_smooth.py" -- \
      Space_Lightmap SimpleBake "$DN/Space_Lightmap_combined.1001.exr"
  fi
  if [ "${EB_ISLAND_SMOOTH:-0}" = all ] || [ "${EB_ISLAND_SMOOTH:-0}" = furniture ]; then
    # one Blender per sheet, EB_ISM_PAR at a time. Default 1 (all sheets in one process): measured 2026-11-18,
    # 8 sheets 525 s in one process, 736 s with 2 at a time (RAM 24 of 29 GB, CPU shared), 3 at a time ran out of RAM
    ism_one() { "${ISM_ENV[@]}" ISM_MODE="${EB_FURN_ISM_MODE:-${EB_ISM_MODE:-noisy}}" ISM_SEAM="${EB_ISM_SEAM:-0}" \
      "$EB_BLENDER" -b --python-exit-code 1 "$P/furniture_prebake_combined.blend" --python "$EB_PIPE/island_smooth.py" -- \
      Furniture_High SimpleBake "$@"; }
    ism_par() {
      local f rc=0 pids=() n="${EB_ISM_PAR:-1}"
      if [ "${EB_ISM_SEAM:-0}" = 1 ] || [ "$n" -le 1 ]; then ism_one "$DN"/Furniture_High_combined.*.exr; return; fi
      # tile 1001 first and alone: it bakes / caches the island ids the other sheets read (ISM_IDS_CACHE)
      ism_one "$DN"/Furniture_High_combined.1001.exr || return $?
      for f in "$DN"/Furniture_High_combined.*.exr; do      # seam stitch needs all sheets in one process (above)
        [ "${f##*.1001.}" = exr ] && continue
        while [ "$(jobs -rp | wc -l)" -ge "$n" ]; do wait -n || rc=$?; done
        ism_one "$f" & pids+=($!)
      done
      for f in "${pids[@]}"; do wait "$f" 2>/dev/null || { s=$?; [ $s -ne 127 ] && rc=$s; }; done
      return $rc
    }
    step island_smooth_furniture ism_par
  fi
  CMDS=(); PRUN="$(post_runner)"
  while read -r f; do
    CMDS+=("$PRUN '$EB_PIPE/exr_to_agx_png.py' -- '$PNG' '$f'")
  done < "$DN/list.txt"
  EB_PAR_MAX="$([ "$PRUN" = "$(post_runner_blender)" ] && echo "${EB_PAR_MAX:-0}" || echo "${EB_POST_PAR:-6}")" step png par "${CMDS[@]}"
  rm -f "$DN/list.txt" "$DN/list_win.txt"
  done_stage denoise "$K_DN"
fi

# ---------------------------------------------------------------- web: baked_ready first, optimized_ready after
# (docs/async_web_export.md). EB_WEB_ASYNC=1 runs web_opt in the background while QA goes on.
web_opt_job() {
  step web_opt env EB_WEBOPT_TOOLS="$EB_WEBOPT_TOOLS" WEB_ASSET_STORE="$EB_WEB_ASSET_STORE" python3 "$EB_PIPE/web_opt.py" "$WEB"
  python3 "$EB_PIPE/bake_status.py" "$WEB" optimized_ready --atlas-hash "$(atlas_hash)"
  done_stage web_final "$K_WF"
}
WEBOPT_PID=""
if [ -n "$WEBPREP_PID" ]; then
  wait "$WEBPREP_PID" || die "web GLB job failed (logs/web_glb.log, logs/web_opt_early.log)"
fi
K_WF=$(key "$K_WG" "$K_DN" "$K_BF" "$(code web_opt.py furn_lod.py furn_far.py bake_status.py glb_atlas_check.py lm_stats.py)" "${EB_FURN_LOD:-1}")
WF_OUT="$WEB/furniture_high.opt.glb"; [ "${EB_FURN_LOD:-1}" = 1 ] && WF_OUT="$WEB/furniture_lods.json"
if want web && fresh web_final "$K_WF" "$WF_OUT"; then
  find "$WEB/lmc" -type f -delete
  cp "$PNG"/Furniture_High_combined.*.png "$PNG"/Space_Lightmap_combined.*.png "$WEB/lmc/"
  # scene-linear brightness distribution of the sheets -> manifest.combined.stats (viewer Light Strength mode)
  step lm_stats "$EB_BLENDER" -b --factory-startup --python-exit-code 1 --python "$EB_PIPE/lm_stats.py" -- "$WEB" "$DN"/*.exr
  if ls "$RAW"/Furniture_High_alpha.*.png >/dev/null 2>&1; then          # only when the bake made a sheet
    cp "$RAW"/Furniture_High_alpha.*.png "$WEB/lmc/"
    step web_manifest_alpha python3 "$EB_PIPE/web_manifest_combined.py" "$WEB" --alpha
  fi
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
# run_info.json: what this run did, shown by the viewer's compare panel
EB_ALPHA_MODE="$ALPHA_MODE" python3 - "$WEB" "$EB_LOG_DIR/steps.tsv" "$RAW" <<'PY' || true
import json, os, sys, glob
web, steps, raw = sys.argv[1:4]
rows = [l.rstrip('\n').split('\t') for l in open(steps) if l.strip()]
st = json.load(open(os.path.join(web, 'bake_status.json'))) if os.path.exists(os.path.join(web, 'bake_status.json')) else {}
h = {x['state']: x['since_start_s'] for x in st.get('history', [])}
alpha_sheet = bool(glob.glob(os.path.join(raw, 'Furniture_High_alpha.*.png')))
opt = [f"alpha sheet: {'baked' if alpha_sheet else 'none (material alpha on UV0)'} (EB_ALPHA_SHEET={os.environ.get('EB_ALPHA_MODE')})",
       f"web GLB next to the bake: {os.environ.get('EB_WEB_EARLY', '1') == '1'}",
       f"early web_opt (geometry + material KTX2): {os.environ.get('EB_WEB_EARLY_OPT', '1') == '1'}",
       'fill / PNG: one process per sheet', f"bake engine: {os.environ.get('EB_BAKE_ENGINE_USED', 'cycles')}",
       f"stage cache: {os.environ.get('EB_STAGE_CACHE', '1') == '1'}",
       f"web_opt after baked_ready in background: {os.environ.get('EB_WEB_ASYNC', '0') == '1'}"]
info = {'optimizations': opt, 'baked_ready_s': h.get('baked_ready'), 'optimized_ready_s': h.get('optimized_ready'),
        'total_s': round(sum(float(r[1]) for r in rows if len(r) > 1), 1),
        'steps': [{'step': r[0], 'sec': float(r[1]), 'rc': r[2] if len(r) > 2 else ''} for r in rows]}
json.dump(info, open(os.path.join(web, 'run_info.json'), 'w'), ensure_ascii=False, indent=1)
PY
echo "$(date -Is) PIPELINE DONE $FROM..$TO" | tee -a "$EB_LOG_DIR/pipeline.log"
# column(1) is not in the render image (util-linux bsdextrautils): print the steps without it there.
if command -v column >/dev/null; then column -t "$EB_LOG_DIR/steps.tsv" | tail -50; else tail -50 "$EB_LOG_DIR/steps.tsv"; fi
