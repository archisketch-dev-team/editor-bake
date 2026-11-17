B=/home/archi/blender/blender-5.2.1-linux-x64/blender
S=/mnt/c/Users/archi/.kiro/crew/scratch
P=/mnt/d/bake-20261110/prebake
W=/home/archi/bake-20261110/combined
SPP=${LM_SAMPLES:-128}
TAG=${LM_TAG:-$SPP}            # output name tag, e.g. 64ns = 64 spp, no zfighting solver
IN=${LM_IN:-128_white}         # input <stem>_prebake_<IN>.blend
TPX=${LM_TILE_PX:-1024}
mkdir -p $W
tr -d '\r' < $S/combined_setup.py > $W/combined_setup.py
for f in orient_probe.py orient_parts.py; do tr -d '\r' < $S/$f > $W/$f; done
run() {  # $1 file stem, $2 object
  LM_SAMPLES=$SPP $B -b --python-exit-code 1 --python $W/combined_setup.py -- \
    $P/$1_prebake_${IN}.blend $P/$1_prebake_${TAG}_combined.blend $2 $TPX $P/bake$TAG > $W/$1_$TAG.log 2>&1
  echo "=== $1 tag=$TAG exit=$? $(date +%T)" >> $W/$1_$TAG.log
  grep -E '^(SOLVER_OFF|ORIENT|SETUP|BAKED|===)|Error|Traceback' $W/$1_$TAG.log | cut -c1-400
}
[ "${LM_ONLY:-space}" = space ] && run space Space_Lightmap
[ "${LM_ONLY:-furniture}" = furniture ] && run furniture Furniture_High
