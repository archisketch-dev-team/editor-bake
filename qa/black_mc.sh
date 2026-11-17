B=/home/archi/blender/blender-5.2.1-linux-x64/blender
P=/mnt/d/bake-20261110/prebake
tr -d '\r' < /mnt/c/Users/archi/.kiro/crew/scratch/black_faces.py > /tmp/black_faces.py
$B -b --python /tmp/black_faces.py -- $P/furniture_prebake_k4mc_combined.blend $P/bakek4mc_pf 2>&1 | grep -E '^BLACK|Traceback|Error' \
  | grep -oE '"faces.*"dark_lt_5pct_median_area": [0-9.]+|Traceback.*|Error.*'
