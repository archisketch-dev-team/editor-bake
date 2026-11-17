# furniture glb for the repacked UV, then the delivery build (meshopt + KTX2) for the 4096 layout
set -u
S=/mnt/c/Users/archi/.kiro/crew/scratch
B=/home/archi/blender/blender-5.2.1-linux-x64/blender
W=/mnt/d/bake-20261110/web
tr -d '\r' < $S/furn_web.py > /tmp/furn_web.py
T=$(date +%s)
FURN_MODE=high $B -b --python-exit-code 1 --python /tmp/furn_web.py -- /home/archi/bake-20261110/furn4k /mnt/d/bake-20261110/furn4k \
  /mnt/d/bake-20261110/space $W 2>&1 | grep -a -E 'FURN_WEB done|Traceback' | head -3
echo "glb wall s: $(( $(date +%s) - T ))"; T=$(date +%s)
python3 - <<'PY'
import json
p = '/mnt/d/bake-20261110/web/manifest.json'
m = json.load(open(p))
m['delivery'] = None
m['shade'] = False
m['combined'] = {'space': 'lmc/Space_Lightmap_combined', 'furniture': 'lmc/Furniture_High_combined', 'alpha': 'lmc/Furniture_High_alpha',
                 '_note': '4096 Combined bake: furniture 128 spp (open sheets both sides), space 64 spp; fill, OIDN, AgX High Contrast'}
json.dump(m, open(p, 'w'), ensure_ascii=False)
print('furniture tiles', sorted({x['tile'] for x in m['furniture_high']['meshes']}))
PY
tr -d '\r' < $S/web_opt.py > /tmp/web_opt.py
python3 /tmp/web_opt.py $W 2>&1 | grep -E 'WEB_OPT|Traceback|Error' | cut -c1-700
echo "web_opt wall s: $(( $(date +%s) - T ))"
ls -la $W/furniture_high.glb $W/furniture_high.opt.glb $W/furniture_mobile.glb $W/lmc/ | head -30
