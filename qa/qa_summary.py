import json
t = open('/tmp/qa.out').read()
d = json.loads(t[t.index('{'):])
for v, r in d.items():
    print(v, {k: r[k] for k in r if 'vs' in k}, 'black%', {k: r[k]['black_pct'] for k in r if 'vs' not in k})
