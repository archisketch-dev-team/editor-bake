tr -d '\r' < /mnt/c/Users/archi/.kiro/crew/scratch/bedbase_probe.py > /tmp/bedbase_probe.py
P=/mnt/d/bake-20261110/prebake
/home/archi/blender/blender-5.2.1-linux-x64/blender -b --python /tmp/bedbase_probe.py -- \
  $P/furniture_prebake_k4_combined.blend $P/bakek4 $P/furniture_prebake_k4mc_combined.blend $P/bakek4mc 2>&1 | grep -E '^BEDBASE|Traceback|Error' | cut -c1-1500
