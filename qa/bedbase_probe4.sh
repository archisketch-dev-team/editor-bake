tr -d '\r' < /mnt/c/Users/archi/.kiro/crew/scratch/bedbase_probe4.py > /tmp/bb4.py
P=/mnt/d/bake-20261110/prebake
O=/mnt/c/Users/archi/workplace/kirocrew-workspace/dashboard_chat-7-1793240255/bbtmp
mkdir -p $O
/home/archi/blender/blender-5.2.1-linux-x64/blender -b --python /tmp/bb4.py -- material_05.004 $O \
  old $P/furniture_prebake_k4_combined.blend $P/bakek4_pp_dn new $P/furniture_prebake_k4mc_combined.blend $P/bakek4mc_pf_dn 2>&1 | grep -E '^BB4|Traceback|Error' | cut -c1-500
