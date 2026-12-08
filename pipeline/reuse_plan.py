"""Partial furniture rebake: which placements need a new bake, and what the last bake leaves to reuse.

  plan  <base_dir> <keys.json> <furn_placement.json> <recipe> <out plan.json>
  none  <out plan.json> [reason]                         (no base: a full bake)
  save  <keys.json> <furn_placement.json> <recipe> <hist.npz> <png_dir> <raw_dir> <plan.json> <out_dir>

A bake leaves <out_dir> = web/reuse/: keys.json (pipeline/reuse_keys.py + the atlas block of every piece + the
recipe), hist.npz (brightness histogram per block, pipeline/lm_stats.py) and png/ (the final furniture sheets).
The next bake of the same or a copied project gets it as <base_dir>.

A placement is rebaked when its own key is new, its block size changed, or something changed near it: a placement
added or removed within EB_REUSE_REACH_M (2 m) of its box, a light or a space mesh cell (walls, windows, doors)
within EB_REUSE_LIGHT_REACH_M (6 m). Heavy page bakes only shade with furniture within 1.5 m, so 2 m covers the
furniture a full bake would use. Anything else keeps its pixels: same bake input, same surroundings.
A different recipe (pipeline code, bake settings), world, sun or atlas grid means a full bake, and so does a plan
that rebakes more than EB_REUSE_MAX_DIRTY (0.6) of the faces or more faces than one bake can hold."""
import hashlib
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

NB, LOG_LO, LOG_HI = 1024, -6.0, 3.0          # brightness histogram: log10 bins over 1e-6 .. 1e3
SHEET = 'Furniture_High_combined.{}.png'
ALPHA = 'Furniture_High_alpha.{}.png'


def udim(tile):
    """Atlas page index of lm_repack.py (tile % 10, tile // 10) -> UDIM number."""
    return 1001 + tile % 10 + 10 * (tile // 10)


def page(number):
    n = number - 1001
    return n % 10 + 10 * (n // 10)


def _box(entry, grow):
    return np.array(entry['lo'], float) - grow, np.array(entry['hi'], float) + grow


def make_plan(base, base_dir, new, place, recipe, reach=20.0, light_reach=60.0, max_dirty=0.6, max_faces=8_000_000):
    """base / new: keys.json dicts (base also has recipe, tile_px, gap and per piece 'place'); place: the new
    furn_placement.json. reach / light_reach in scene units (10 cm)."""
    total = sum(v['faces'] for v in new['pieces'].values())
    out = {'mode': 'full', 'faces': total}

    def full(reason, **extra):
        return {**out, 'reason': reason, **extra}

    if base is None:
        return full('no_base')
    out['base'] = base.get('bake', {})
    if base.get('version') != 1 or base.get('recipe') != recipe:
        return full('recipe')
    if base.get('global') != new['global']:
        return full('global')
    if (base.get('tile_px'), base.get('gap'), base.get('cell')) != (place['tile_px'], place['gap'], new['cell']):
        return full('atlas')
    if not (Path(base_dir) / 'hist.npz').is_file():
        return full('base_hist_missing')
    bp, npc = base['pieces'], new['pieces']
    base_n, new_n = Counter(v['own'] for v in bp.values()), Counter(v['own'] for v in npc.values())
    by_own = {v['own']: k for k, v in bp.items() if base_n[v['own']] == 1}
    boxes = [_box(v, reach) for v in npc.values() if v['own'] not in base_n]          # added
    boxes += [_box(v, reach) for v in bp.values() if v['own'] not in new_n]           # removed
    added_removed = len(boxes)
    bl = {(x['key'], tuple(x['pos'])) for x in base.get('lights', [])}
    nl = {(x['key'], tuple(x['pos'])) for x in new.get('lights', [])}
    for _key, pos in bl ^ nl:
        boxes.append(_box({'lo': pos, 'hi': pos}, light_reach))
    cell = float(new['cell'])
    be, ne = base.get('env', {}), new.get('env', {})
    env_changed = [c for c in sorted(set(be) | set(ne)) if be.get(c) != ne.get(c)]
    for c in env_changed:
        lo = np.array([float(x) for x in c.split(',')]) * cell
        boxes.append((lo - light_reach, lo + cell + light_reach))
    lo = np.array([b[0] for b in boxes]).reshape(-1, 3)
    hi = np.array([b[1] for b in boxes]).reshape(-1, 3)
    dirty, clean, why = [], [], Counter()
    for key in sorted(npc, key=int):
        v = npc[key]
        new_place = [int(x) for x in place['place'][int(key)]]
        b = by_own.get(v['own']) if new_n[v['own']] == 1 else None
        if b is None:
            why['new'] += 1; dirty.append([int(key), new_place]); continue
        base_place = [int(x) for x in bp[b]['place']]
        if base_place[3] != new_place[3]:
            why['block_size'] += 1; dirty.append([int(key), new_place]); continue
        plo, phi = np.array(v['lo'], float), np.array(v['hi'], float)
        if len(lo) and np.any(np.all((lo <= phi) & (hi >= plo), axis=1)):
            why['near_change'] += 1; dirty.append([int(key), new_place]); continue
        clean.append([int(key), int(b), base_place, new_place])
    dirty_faces = sum(npc[str(d[0])]['faces'] for d in dirty)
    missing = sorted({c[2][0] for c in clean if not (Path(base_dir) / 'png' / SHEET.format(udim(c[2][0]))).is_file()})
    stats = {'pieces': len(npc), 'dirty': len(dirty), 'clean': len(clean), 'dirty_faces': dirty_faces,
             'dirty_share': round(dirty_faces / max(total, 1), 4), 'why': dict(why),
             'changed': {'pieces': added_removed, 'lights': len(bl ^ nl), 'env_cells': len(env_changed)}}
    if missing:
        return full('base_png_missing', **stats)
    if dirty_faces > max_dirty * total:
        return full('too_many', **stats)
    if dirty_faces > max_faces:
        return full('dirty_heavy', **stats)
    return {**out, 'mode': 'reuse', 'reason': 'ok', **stats, 'tile_px': place['tile_px'], 'gap': place['gap'],
            'tiles': sorted({int(p[0]) for p in place['place']}), 'dirty_pieces': dirty, 'clean_pieces': clean}


# ---------------------------------------------------------------- brightness histograms (lm_stats.py)
def hist(y):
    """Histogram of the texels > 0 (scene linear luminance) on the fixed log bins."""
    y = y[y > 0]
    i = np.floor((np.log10(y) - LOG_LO) / (LOG_HI - LOG_LO) * NB).astype(np.int64)
    return np.bincount(np.clip(i, 0, NB - 1), minlength=NB)


def percentiles(h, qs):
    """np.percentile (linear) of the samples behind a histogram, the value spread evenly in log inside a bin."""
    h = np.asarray(h, np.float64)
    c = np.cumsum(h)
    n = c[-1]
    out = {}
    for qq in qs:
        pos = qq / 100 * (n - 1) + 0.5
        b = int(np.searchsorted(c, pos, side='left'))
        b = min(b, NB - 1)
        before = c[b - 1] if b else 0.0
        f = (pos - before) / max(h[b], 1e-12)
        out[f'p{qq}'] = round(float(10 ** (LOG_LO + (b + min(max(f, 0.0), 1.0)) / NB * (LOG_HI - LOG_LO))), 4)
    return out


def block_rows(px, tile_px, gap):
    """Rows / columns of a block plus half the gap around it, in a Blender image array (row 0 = bottom)."""
    t, x, y, s = px
    r = gap // 2
    return slice(max(y - r, 0), min(y + s + r, tile_px)), slice(max(x - r, 0), min(x + s + r, tile_px))


# ---------------------------------------------------------------- commands
def _sha1(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def cmd_plan(base_dir, keys, place_path, recipe, out):
    new = json.loads(Path(keys).read_text())
    place = json.loads(Path(place_path).read_text())
    base_keys = Path(base_dir) / 'keys.json'
    base = json.loads(base_keys.read_text()) if base_keys.is_file() else None
    env = os.environ
    plan = make_plan(base, base_dir, new, place, recipe,
                     reach=float(env.get('EB_REUSE_REACH_M', 2.0)) * 10,
                     light_reach=float(env.get('EB_REUSE_LIGHT_REACH_M', 6.0)) * 10,
                     max_dirty=float(env.get('EB_REUSE_MAX_DIRTY', 0.6)),
                     max_faces=int(env.get('EB_PAGE_HEAVY_FACES', 8_000_000)))
    if base is not None:
        plan['base_keys_sha1'] = _sha1(base_keys)
    Path(out).write_text(json.dumps(plan, sort_keys=True))
    print('REUSE_PLAN', json.dumps({k: v for k, v in plan.items() if k not in ('dirty_pieces', 'clean_pieces')},
                                   sort_keys=True), flush=True)


def cmd_save(keys, place_path, recipe, hist_npz, png_dir, raw_dir, plan_path, out_dir):
    new = json.loads(Path(keys).read_text())
    place = json.loads(Path(place_path).read_text())
    plan = json.loads(Path(plan_path).read_text())
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / 'png').mkdir(parents=True)
    for k, v in new['pieces'].items():
        v['place'] = [int(x) for x in place['place'][int(k)]]
    new.update(recipe=recipe, tile_px=place['tile_px'], gap=place['gap'],
               bake={k: plan.get(k) for k in ('mode', 'reason', 'dirty', 'clean', 'dirty_share')})
    for pattern, src in (('Furniture_High_combined.*.png', png_dir), ('Furniture_High_alpha.*.png', raw_dir)):
        for f in sorted(Path(src).glob(pattern)):
            if '_' not in f.stem.split('.')[-1]:            # not the _p / _m web variants
                shutil.copyfile(f, out / 'png' / f.name)
    shutil.copyfile(hist_npz, out / 'hist.npz')
    (out / 'keys.json').write_text(json.dumps(new, sort_keys=True))
    print('REUSE_SAVE', len(list((out / 'png').iterdir())), 'sheets', out, flush=True)


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == 'plan':
        cmd_plan(*args)
    elif cmd == 'none':
        Path(args[0]).write_text(json.dumps({'mode': 'full', 'reason': args[1] if len(args) > 1 else 'no_base'}))
    elif cmd == 'save':
        cmd_save(*args)
    else:
        raise SystemExit(f'reuse_plan: unknown command {cmd}')
