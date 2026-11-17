# quality check of the model-cache path: warm unwrap -> repack -> prebake -> white -> recalc -> 128 spp bake -> fill
set -u
S=/mnt/c/Users/archi/.kiro/crew/scratch
P=/mnt/d/bake-20261110/prebake
SW=/home/archi/bake-20261110/space
W=/home/archi/bake-20261110/furn4k_mc_warm
OUT=/mnt/d/bake-20261110/furn4k_mc_warm
B=/home/archi/blender/blender-5.2.1-linux-x64/blender
for f in lm_repack.py white_materials.py normals_fix.py space_repack.py combined_post.py combined_run.sh; do tr -d '\r' < $S/$f > /tmp/$f; done
tr -d '\r' < $S/furn_lm.py > $W/furn_lm.py
T=$(date +%s)
cp $W/furn_unwrap_high.blend $W/furn_unwrap_high_base.blend
LM_TILE=4096 LM_MAX_TILES=4 LM_MAX_BOOST=2 $B -b --python /tmp/lm_repack.py -- $W/furn_unwrap_high_base.blend $W/furn_unwrap_high.blend 2>&1 | grep -E '^REPACK|Traceback' | cut -c1-300
echo "repack s: $(( $(date +%s) - T ))"; T=$(date +%s)
FURN_MODE=high LM_TILE=4096 LM_SAVE_PREBAKE=$P/furniture_prebake_4kmc.blend LM_PREBAKE_ONLY=1 \
  $B -b --python-exit-code 1 --python $W/furn_lm.py -- bake $SW $W $OUT $SW /home/archi/workspace/rpf-bake-hl/modeling/bake > $W/bake.log 2>&1
$B -b --python /tmp/white_materials.py -- $P/furniture_prebake_4kmc.blend $P/furniture_prebake_4kmc_white.blend 2>&1 | grep -E '^WHITE|Traceback' | cut -c1-120
LM_SMART_NORMALS=0 $B -b --python /tmp/normals_fix.py -- $P/furniture_prebake_4kmc_white.blend $P/furniture_prebake_4kmc_nf.blend x 2>&1 | grep -E '^NORMALS_FIX|Traceback'
$B -b --python /tmp/space_repack.py -- $P/furniture_prebake_4kmc_nf.blend $P/furniture_prebake_4kmc_nf.blend 2>&1 | grep -E 'Traceback'
echo "prep s: $(( $(date +%s) - T ))"; T=$(date +%s)
LM_SAMPLES=128 LM_TAG=k4mc LM_IN=4kmc_nf LM_TILE_PX=4096 LM_NO_SOLVER=1 LM_ORIENT=1 LM_PROBE_PX=512 LM_TWO_SIDED=sheet \
  LM_ALPHA_SHEET=1 LM_ONLY=furniture bash /tmp/combined_run.sh | grep -E '^(ORIENT|BAKED|===)' | cut -c1-200
echo "bake s: $(( $(date +%s) - T ))"; T=$(date +%s)
mkdir -p $P/bakek4mc_pf
$B -b --factory-startup --python /tmp/combined_post.py -- $P/bakek4mc $P/bakek4mc_pf Furniture_High_combined 3 2>&1 | grep -E 'Traceback'
echo "post s: $(( $(date +%s) - T ))"
rm -f $P/*.blend1 $W/*.blend1
