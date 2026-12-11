#!/usr/bin/env bash
# Planner GLTFLoader compatibility page, built from git refs (not a working tree):
#   GLTFLoader_old.js = <base ref> (default origin/develop), GLTFLoader_new.js = <pr ref>.
# Usage: qa/planner_compat.sh <planner_repo> <out_dir> [pr_ref] [base_ref]
# Then serve <out_dir>/.. on 127.0.0.1 and call runTest('old'|'new', glb) / runUvCompare(...)
set -Eeuo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
PL="$1"; OUT="$2"
PR="${3:-origin/fix/gltf-uv1-meshopt-decoder}"; BASE="${4:-origin/develop}"
F=packages/player/src/components/three/loader/GLTFLoader.js
mkdir -p "$OUT"
git -C "$PL" fetch -q origin
git -C "$PL" show "$PR:$F" > "$OUT/GLTFLoader_new.js"
git -C "$PL" show "$BASE:$F" > "$OUT/GLTFLoader_old.js"
NM="$PL/node_modules/three"
[ -f "$NM/package.json" ] || { echo "ERROR: $NM missing (npm install in the Planner repo)"; exit 1; }
cp "$NM/build/three.module.js" "$NM/build/three.core.js" "$NM/examples/jsm/libs/meshopt_decoder.module.js" "$OUT/"
cp "$REPO/web/plannertest/index.html" "$REPO/web/plannertest/ao_uv1.gltf" "$REPO/web/plannertest/sentry_stub.js" "$OUT/"
{
  echo "three $(python3 -c "import json;print(json.load(open('$NM/package.json'))['version'])")"
  echo "new  $PR $(git -C "$PL" rev-parse --short "$PR")"
  echo "old  $BASE $(git -C "$PL" rev-parse --short "$BASE")"
} | tee "$OUT/versions.txt"
