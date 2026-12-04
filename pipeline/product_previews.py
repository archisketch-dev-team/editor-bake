#!/usr/bin/env python3
"""Write each product's main preview image into web/scene_info.json ("previews": {productId: url}) for the viewer's
CAD product detail (its first picture).

Usage: product_previews.py <api host> <cdn url> <web folder>

Reads POST <api>/product/public/v2/components/multi/detail (public, no login) for the products of scene_info.json and
of the furniture schedule in plan.svg (data-product), and takes the image the planner shows for a product (player
ProductHelper): component.previewImage, else the first of the images made when the 3D model was uploaded
(modeling.images[0]). A URL is kept only when it is https on the viewer's own CDN. On any failure nothing is written and the exit code stays 0: the pictures are optional and must never fail
a bake (the viewer then shows the drawing).
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

CHUNK = 50                                     # ids per request


def main_image(entry):
    component, modeling = entry.get('component') or {}, entry.get('modeling') or {}
    first = (modeling.get('images') or [None])[0] or {}
    return (component.get('previewImage') or {}).get('url') or first.get('url')


def fetch(api, ids):
    body = json.dumps({'ids': ids, 'includeDeleted': True}).encode()
    req = urllib.request.Request(f'{api}/product/public/v2/components/multi/detail', data=body,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r).get('result') or []


def previews(api, cdn, ids):
    prefix = cdn.rstrip('/') + '/'
    out = {}
    for i in range(0, len(ids), CHUNK):
        for entry in fetch(api, ids[i:i + CHUNK]):
            pid, url = (entry.get('component') or {}).get('id'), main_image(entry)
            ok = isinstance(url, str) and url.startswith(prefix) and url.startswith('https://') and len(url) < 500
            if pid in ids and ok and not re.search(r'[\s"<>\\]', url):
                out[pid] = url
    return out


def main(argv):
    api, cdn, web = argv
    try:
        path = Path(web) / 'scene_info.json'
        if not path.exists():
            print('product previews: no scene_info.json')
            return
        info = json.loads(path.read_text())
        plan = Path(web) / 'plan.svg'
        ids = {str(p.get('id') or '') for r in info.get('rooms', []) for p in r.get('pieces', [])}
        ids |= set(re.findall(r'data-product="([^"]*)"', plan.read_text())) if plan.exists() else set()
        ids = sorted(i for i in ids if re.fullmatch(r'[A-Za-z0-9_-]{1,64}', i))
        found = previews(api, cdn, ids) if ids else {}
        if not found:
            print('product previews: none')
            return
        info['previews'] = found
        path.write_text(json.dumps(info, ensure_ascii=False, indent=1))
        print(f'product previews: {len(found)} / {len(ids)}')
    except Exception as error:                      # noqa: BLE001 - optional step
        print('product previews skipped:', error, file=sys.stderr)


if __name__ == '__main__':
    main(sys.argv[1:])
