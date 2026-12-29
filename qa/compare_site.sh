#!/usr/bin/env bash
# Before / After comparison site for the local viewer.
# Usage: qa/compare_site.sh <site_dir> <before_web_dir> <after_web_dir> [port]
#   <site_dir>/before, <site_dir>/after : hard-link copies (nothing of the runs is overwritten;
#   the viewer files index.html / run_info.json are written as new files, not through the links)
#   then serves <site_dir> on 127.0.0.1:<port> (default 8770) and prints the URLs.
set -Eeuo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
SITE="$1"; BEFORE="$2"; AFTER="$3"; PORT="${4:-8770}"
mkdir -p "$SITE"
for s in before after; do
  src=$([ $s = before ] && echo "$BEFORE" || echo "$AFTER")
  [ -f "$src/manifest.json" ] || { echo "ERROR: no manifest.json in $src"; exit 1; }
  rm -rf "${SITE:?}/$s.new"; cp -al "$src" "$SITE/$s.new"
  rm -f "$SITE/$s.new/index.html"; cp "$REPO/web/index.html" "$SITE/$s.new/index.html"
  rm -rf "${SITE:?}/$s.old"; [ -d "$SITE/$s" ] && mv "$SITE/$s" "$SITE/$s.old"
  mv "$SITE/$s.new" "$SITE/$s"; rm -rf "${SITE:?}/$s.old"
done
cp "$REPO/web/compare.html" "$SITE/index.html"
pkill -f "http.server $PORT" 2>/dev/null || true
cd "$SITE"
setsid nohup python3 -m http.server "$PORT" --bind 127.0.0.1 > "$SITE/server.log" 2>&1 < /dev/null &
sleep 1
for u in index.html before/index.html after/index.html before/manifest.json after/furniture_high.glb; do
  printf '%s %s\n' "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/$u")" "http://127.0.0.1:$PORT/$u"
done
echo "A/B: http://127.0.0.1:$PORT/before/index.html?ab=../after/"
