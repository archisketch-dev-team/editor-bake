# old (global clean-up) vs new (model cache) bake of the same scene, same 128 spp, same fill;
# raw = bake as written (no fill, no denoise), fin = fill + OIDN
set -u
S=/mnt/c/Users/archi/.kiro/crew/scratch
P=/mnt/d/bake-20261110/prebake
B=/home/archi/blender/blender-5.2.1-linux-x64/blender
Q=$S/qa; mkdir -p $Q
for f in combined_result.py qa_render.py; do tr -d '\r' < $S/$f > /tmp/$f; done
SP="Space_Lightmap=$P/bakek4_pf_dn/Space_Lightmap_combined.<UDIM>.exr"
mk() {  # name setup_blend furniture_dir
  $B -b --python /tmp/combined_result.py -- $2 /tmp/qa_$1.blend "Furniture_High=$3/Furniture_High_combined.<UDIM>.exr" "$SP" 2>&1 | grep -E 'Traceback|Error' 
  $B -b --python /tmp/qa_render.py -- /tmp/qa_$1.blend $Q/$1 2>&1 | grep -E '^QA_DONE|Traceback'
  rm -f /tmp/qa_$1.blend /tmp/qa_$1.blend1
}
mk old_raw $P/furniture_prebake_k4_combined.blend $P/bakek4
mk new_raw $P/furniture_prebake_k4mc_combined.blend $P/bakek4mc
mk old_fin $P/furniture_prebake_k4_combined.blend $P/bakek4_pp_dn
mk new_fin $P/furniture_prebake_k4mc_combined.blend $P/bakek4mc_pf_dn
python3 $S/qa_compare.py
