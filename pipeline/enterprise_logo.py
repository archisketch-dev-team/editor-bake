#!/usr/bin/env python3
"""Write the enterprise's logo URL into web/manifest.json ("enterprise_logo") for the viewer's CAD sheet.

Usage: enterprise_logo.py <api host> <cdn url> <enterpriseId> <web folder>

Reads GET <api>/v1/public/enterprise/<id> (public, no login) -> enterprise.logoImage. The URL is kept only when it
is https on the viewer's own CDN. Without an id, without a logo or on any failure nothing is written and the exit
code stays 0: the logo is optional and must never fail a bake.
"""
import json
import re
import sys
import urllib.request
from pathlib import Path


def logo_url(api, cdn, enterprise_id):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', enterprise_id or ''):
        return None
    with urllib.request.urlopen(f'{api}/v1/public/enterprise/{enterprise_id}', timeout=20) as r:
        url = (json.load(r).get('enterprise') or {}).get('logoImage')
    ok = isinstance(url, str) and url.startswith(cdn.rstrip('/') + '/') and url.startswith('https://') and len(url) < 500
    return url if ok and not re.search(r'[\s"<>\\]', url) else None


def main(argv):
    api, cdn, enterprise_id, web = argv
    try:
        url = logo_url(api, cdn, enterprise_id)
        path = Path(web) / 'manifest.json'
        if not url or not path.exists():
            print('enterprise logo: none')
            return
        man = json.loads(path.read_text())
        man['enterprise_logo'] = url
        path.write_text(json.dumps(man))
        print('enterprise logo:', url)
    except Exception as error:                      # noqa: BLE001 - optional step
        print('enterprise logo skipped:', error, file=sys.stderr)


if __name__ == '__main__':
    main(sys.argv[1:])
