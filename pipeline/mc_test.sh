# model cache: cold run (fills the cache) then warm run (other work dir, same models)
set -u
SW=/home/archi/bake-20261110/space
B=/home/archi/blender/blender-5.2.1-linux-x64/blender
export FURN_MODE=high LM_TILE=4096 LM_MAX_TILES=8 LM_NO_ORIENT=1 LM_PX_PER_CM=1.0 LM_MIN_TEXELS_PER_FACE=4
export LM_MODEL_CACHE=1 LM_MODEL_CACHE_DIR=/home/archi/bake-20261110/model_cache
rm -rf $LM_MODEL_CACHE_DIR
for RUN in cold warm; do
  W=/home/archi/bake-20261110/furn4k_mc_$RUN; OUT=/mnt/d/bake-20261110/furn4k_mc_$RUN
  mkdir -p $W $OUT
  tr -d '\r' < /mnt/c/Users/archi/.kiro/crew/scratch/furn_lm.py > $W/furn_lm.py
  T=$(date +%s)
  $B -b --python-exit-code 1 --python $W/furn_lm.py -- unwrap $SW $W $OUT $SW /home/archi/workspace/rpf-bake-hl/modeling/bake > $W/unwrap.log 2>&1
  echo "=== $RUN exit=$? $(( $(date +%s) - T ))s"
  grep -E '^FURN_LM (open|items|pack|dedup|buried|saved)|Traceback|Error' $W/unwrap.log | cut -c1-200
  grep -o ' model_cache \| stored \| reunwrap \| reunwrap_stretch \| own ' $W/unwrap.log | sort | uniq -c
  grep -o "'uv2_method': '[A-Z]*'" $W/unwrap.log | sort | uniq -c
  grep 'coplanar dropped' $W/unwrap.log | awk '{d+=$4; p+=$6} END {print "coplanar dropped", d, "pushed", p, "lines", NR}'
done
du -sh $LM_MODEL_CACHE_DIR; ls $LM_MODEL_CACHE_DIR | wc -l
tr -d '\r' < /mnt/c/Users/archi/.kiro/crew/scratch/mat_count.py > /tmp/mat_count.py
for RUN in cold warm; do
  $B -b --python /tmp/mat_count.py -- /home/archi/bake-20261110/furn4k/furn_unwrap_high_base.blend \
    /home/archi/bake-20261110/furn4k_mc_$RUN/furn_unwrap_high.blend 2>&1 | grep -E '^MC|Traceback' | cut -c1-600
done
