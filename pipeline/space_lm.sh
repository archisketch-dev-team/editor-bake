# usage: space_lm.sh <unwrap|bake>
set -u
STAGE=$1
W=/home/archi/bake-20261110/space
OUT=/mnt/d/bake-20261110/space
mkdir -p $W $OUT
tr -d '\r' < /mnt/c/Users/archi/.kiro/crew/scratch/space_lm.py > $W/space_lm.py
/home/archi/blender/blender-5.2.1-linux-x64/blender -b --python-exit-code 1 --python $W/space_lm.py -- \
  $STAGE /mnt/c/Users/archi/Downloads/test.blend $W $OUT $W > $W/$STAGE.log 2>&1
echo "=== exit=$? $(date +%T)" >> $W/$STAGE.log
