tr -d '\r' < /mnt/c/Users/archi/.kiro/crew/scratch/bedbase_probe2.py > /tmp/bedbase_probe2.py
P=/mnt/d/bake-20261110/prebake
for m in material_05.004 material_04; do
/home/archi/blender/blender-5.2.1-linux-x64/blender -b --python /tmp/bedbase_probe2.py -- \
  $P/furniture_prebake_k4mc_combined.blend $P/bakek4mc $m 2>&1 | grep -E '^BB2|Traceback|Error' | cut -c1-2500
done
