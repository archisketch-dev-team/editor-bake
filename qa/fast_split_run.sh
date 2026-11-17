set -u
S=/mnt/c/Users/archi/.kiro/crew/scratch
W=/tmp/webprof
cp /mnt/d/bake-20261110/web/manifest.json $W/
tr -d '\r' < $S/furn_web.py > /tmp/furn_web.py
tr -d '\r' < $S/glb_tri_cmp.py > /tmp/glb_tri_cmp.py
T=$(date +%s)
FURN_MODE=high /home/archi/blender/blender-5.2.1-linux-x64/blender -b --python /tmp/furn_web.py -- \
  /home/archi/bake-20261110/furn4k_mc_warm /mnt/d/bake-20261110/furn4k_mc_warm /mnt/d/bake-20261110/space $W 2>&1 \
  | grep -a -E 'FURN_WEB done|Traceback|Error' | cut -c1-160
echo "wall s: $(( $(date +%s) - T ))"
/home/archi/blender/blender-5.2.1-linux-x64/5.2/python/bin/python3.13 /tmp/glb_tri_cmp.py /tmp/furniture_high_slow.glb $W/furniture_high.glb | cut -c1-1500
