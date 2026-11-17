set -u
W=/home/archi/bake-20261110/space
OUT=/mnt/d/bake-20261110/space
L=$W/all.log
: > $L
rm -f $OUT/space_*.exr $OUT/lightmap_*.png $OUT/preview_space_lightmap.png
tr -d '\r' < /mnt/c/Users/archi/.kiro/crew/scratch/space_lm.sh > /tmp/space_lm.sh
bash /tmp/space_lm.sh unwrap; tail -1 $W/unwrap.log >> $L
grep -q 'exit=0' $W/unwrap.log || exit 1
tr -d '\r' < /mnt/c/Users/archi/.kiro/crew/scratch/uv_layout.py > /tmp/uv_layout.py
/home/archi/blender/blender-5.2.1-linux-x64/blender -b --factory-startup --python /tmp/uv_layout.py -- $OUT/space_unwrap_object.blend $OUT/uv_layout_8tiles.png > /dev/null 2>&1
bash /tmp/space_lm.sh bake; tail -1 $W/bake.log >> $L
grep -q 'exit=0' $W/bake.log || exit 1
tr -d '\r' < /mnt/c/Users/archi/.kiro/crew/scratch/space_post.py > $W/space_post.py
/home/archi/blender/blender-5.2.1-linux-x64/blender -b --python-exit-code 1 --python $W/space_post.py -- $W $OUT > $W/post.log 2>&1
echo "post exit=$? $(date +%T)" >> $L
echo "=== DONE" >> $L
