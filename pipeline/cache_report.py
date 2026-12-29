"""What one bake took from the shared caches and what it added (web/cache_report.json, uploaded with the result).

The work folder is emptied after a queue job, so this is the record of the run:
  product_lods  registered products: LOD0/1/2 in s3://<bucket>/modelings/<product>/LOD/<level>/<version>.glb
                ('reused' = all three already stored, 'created' = at least one level written by this run)
  model_cache   furn_lm.py prepared models (clean-up + UV2) in <bucket>/projects/_bake-assets/model-cache:
                get_hit / get_miss / put_ok answers of pipeline/model_cache_s3.py
  placements    per furniture placement, where its UV2 came from (model_cache = loaded, not unwrapped again)
  lod0_cache    glb-lod-optimizer build_reduced_blend.py per-mesh LOD0 (<model-cache>/lod0): meshes, cached records
                used (hits: per mesh, budget_hits: placed-budget reductions) and the shared answers (get_hit / get_miss /
                put_ok) for the heavy meshes, from <run>/lod0/scene.lod0.blend.json

usage: cache_report.py <product-lods.json> <furn_out dir> <out.json> [<scene.lod0.blend.json>]
       (missing inputs count as empty)
"""
import collections
import glob
import json
import os
import sys


def load(path, default):
    try:
        with open(path, encoding='utf-8') as source:
            return json.load(source)
    except (OSError, ValueError):
        return default


def build(product_lods_path, furn_out, lod0_path=None):
    lods = load(product_lods_path, {})
    created, reused, skipped = [], [], []
    for product, item in sorted(lods.items()):
        if 'models' not in item:
            skipped.append(product)
        elif len(item.get('reused') or []) == len(item['models']):
            reused.append(product)
        else:
            created.append(product)
    shared = collections.Counter()
    for path in sorted(glob.glob(os.path.join(furn_out, 'report_furn_*.json'))):
        report = load(path, {})
        if isinstance(report, dict):
            shared.update(report.get('shared_model_cache') or {})
    uv = load(os.path.join(furn_out, 'report_furn_uv_high.json'), [])
    sources = collections.Counter(entry.get('uv') for entry in uv if isinstance(entry, dict))
    sample = next((item['models'] for item in lods.values() if 'models' in item), None)
    lod0 = load(lod0_path, {}).get('summary') or {} if lod0_path else {}
    return {
        'product_lods': {'products': len(lods), 'reused': len(reused), 'created': len(created),
                         'skipped': len(skipped), 'created_ids': created, 'skipped_ids': skipped,
                         'sample_keys': sample},
        'model_cache': dict(shared),
        'placements': {'total': len(uv), 'uv_source': dict(sources)},
        'lod0_cache': {'meshes': lod0.get('meshes', 0), 'hits': lod0.get('cache_hits', 0),
                       'budget_hits': lod0.get('budget_cache_hits', 0), 'shared': lod0.get('shared_cache') or {}},
    }


def summary(report):
    p, m, u, l0 = report['product_lods'], report['model_cache'], report['placements'], report['lod0_cache']
    return (f"cache: product LOD {p['reused']} reused / {p['created']} created / {p['skipped']} skipped of {p['products']}; "
            f"model cache hit {m.get('get_hit', 0)} miss {m.get('get_miss', 0)} put {m.get('put_ok', 0)}; "
            f"placements {u['total']} uv {u['uv_source']}; "
            f"LOD0 {l0['hits']}/{l0['meshes']} meshes + {l0['budget_hits']} budget reductions cached, "
            f"shared {l0['shared']}")


if __name__ == '__main__':
    out = build(sys.argv[1], sys.argv[2], sys.argv[4] if len(sys.argv) > 4 else None)
    with open(sys.argv[3], 'w', encoding='utf-8') as target:
        json.dump(out, target, indent=1)
    print(summary(out), flush=True)
