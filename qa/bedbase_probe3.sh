tr -d '\r' < /mnt/c/Users/archi/.kiro/crew/scratch/bedbase_probe3.py > /tmp/bb3.py
P=/mnt/d/bake-20261110/prebake
B=/home/archi/blender/blender-5.2.1-linux-x64/blender
for m in material_05.004 material_04; do
for s in k4mc:bakek4mc_pf_dn k4:bakek4_pp_dn; do
t=${s%%:*}; d=${s##*:}
ls $P/$d/Furniture_High_combined.1001.exr >/dev/null 2>&1 || { echo "skip $d"; continue; }
BB3_DUMP=/tmp/bb3_${m}_$d.json $B -b --python /tmp/bb3.py -- $P/furniture_prebake_${t}_combined.blend $P/$d $m 2>&1 | grep -E 'Traceback|Error' | cut -c1-500
done
done
python3 - <<'PY'
import json, numpy as np, os
for m in ('material_05.004', 'material_04'):
    L = {}
    for d in ('bakek4mc', 'bakek4mc_pf', 'bakek4', 'bakek4_pp', 'bakek4mc_pf_dn', 'bakek4_pp_dn'):
        p = f'/tmp/bb3_{m}_{d}.json'
        if os.path.exists(p): L[d] = np.array(json.load(open(p)), float)
    print(m, {k: round(float(np.median(v)), 4) for k, v in L.items()})
    for a, b in (('bakek4', 'bakek4mc'), ('bakek4_pp_dn', 'bakek4mc_pf_dn'), ('bakek4mc', 'bakek4mc_pf_dn')):
        if a in L and b in L:
            r = L[b] / np.maximum(L[a], 1e-6)
            print(' ', b, '/', a, 'ratio med', round(float(np.median(r)), 3), 'p10', round(float(np.percentile(r, 10)), 3), 'p90', round(float(np.percentile(r, 90)), 3),
                  'abs diff med (srgb-ish x255)', round(float(np.median(abs(L[b] ** (1 / 2.2) - L[a] ** (1 / 2.2)))) * 255, 1))
PY
