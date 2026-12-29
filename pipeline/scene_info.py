"""Rooms and their main furniture for the viewer's room tour (web/scene_info.json).

Run: blender -b <render-engine scene .blend> --python scene_info.py -- <web_dir>
Reads the render engine scene before the bake: floor_<roomId> objects carry the editor room (idprop 'room':
type, label, height) and the children of 'items' carry the product (id, productName, semanticClass,
categoryLabelKo). Coordinates are written in viewer space (Blender units / 10, Y up, -Y forward), the same
transform as the exported GLBs (glTF +Y up).
A failure here never fails the bake: the viewer simply has no room tour.
"""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

WEB = Path(sys.argv[sys.argv.index('--') + 1])
PIECE_CAP = 80                                # pieces listed per room (largest footprint first)
SCALE = 0.1                                   # scene units -> viewer units, as the web export
# real size: the render engine scales the planner's millimetre glTF by 0.015 under 'Anchor', so one scene unit is
# 66.7 mm, not the 100 mm of SCALE. Only the sizes shown to people (size_mm) use it; positions stay in viewer units.
_anchor = bpy.data.objects.get('Anchor')
_anchor_scale = abs(_anchor.matrix_world.to_scale()[0]) if _anchor else 0.0
REAL = (1.0 / _anchor_scale) / 100.0 if _anchor_scale > 1e-6 else 1.0   # viewer metres -> real metres
# what the user looks at in a room, most important first (semanticClass of the render engine)
SKIP = {'ceiling_light', 'wall_light', 'floor_light', 'light', 'lighting', 'door', 'window', 'curtain', 'blind', 'rug', 'carpet'}
ROOM_NAME = {'sofa': '거실', 'bed': '침실', 'dining_table': '다이닝', 'desk': '서재', 'kitchen': '주방', 'sink_cabinet': '주방',
             'bathtub': '욕실', 'toilet': '욕실', 'washbasin': '욕실', 'wardrobe': '드레스룸',
             'meeting_table': '회의실', 'workstation': '업무 공간'}


def web(v):
    return [round(v.x * SCALE, 3), round(v.z * SCALE, 3), round(-v.y * SCALE, 3)]


def web_box(lo, hi):
    a, b = web(lo), web(hi)
    return [min(a[i], b[i]) for i in range(3)], [max(a[i], b[i]) for i in range(3)]


# many products carry no semanticClass: read the name / category too
# offices first: 'Meeting Rm 9인 책상' is a meeting table, not a study desk
KEYWORDS = [('meeting_table', ('회의', 'meeting', 'conference')), ('workstation', ('workstation', 'worstation', '워크스테이션')),
            ('sofa', ('소파', 'sofa', 'landskrona', 'couch')), ('bed', ('침대', 'bed', '매트리스')),
            ('dining_table', ('식탁', 'dining')), ('desk', ('책상', 'desk', '모니터', 'monitor', 'pc')),
            ('wardrobe', ('옷장', 'wardrobe')), ('bathtub', ('욕조', 'bathtub')), ('toilet', ('변기', 'toilet'))]


def kind(o, cls):
    if cls in ROOM_NAME:
        return cls
    text = f"{prop(o, 'productName')} {prop(o, 'categoryLabelKo')} {prop(o, 'categoryLabelEn')}".lower()
    return next((k for k, words in KEYWORDS if any(w in text for w in words)), cls)


def world_box(o):
    if o.instance_type == 'COLLECTION' and o.instance_collection:
        # a repeated product: the render engine places it as a collection instance (same props as an item)
        col = o.instance_collection
        base = o.matrix_world @ Matrix.Translation(-col.instance_offset)
        pts = [base @ c.matrix_world @ Vector(p) for c in col.all_objects if c.type == 'MESH' for p in c.bound_box]
    else:
        pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    for c in (o.children_recursive if not pts or o.instance_type != 'COLLECTION' else []):
        if c.type == 'MESH':
            pts += [c.matrix_world @ Vector(p) for p in c.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def material_names(o):
    objects = o.instance_collection.all_objects if o.instance_type == 'COLLECTION' and o.instance_collection else [o, *o.children_recursive]
    return sorted({slot.material.name for obj in objects if obj.type == 'MESH'
                   for slot in obj.material_slots if slot.material})


def prop(o, key, default=''):
    try:
        v = o[key]
    except KeyError:
        return default
    return v if isinstance(v, (str, int, float)) else default


def rank(item):
    # sofa / bed / dining table first, then the biggest footprint; rugs and flat decor never lead
    boost = 4 if item['class'] in ('sofa', 'bed', 'dining_table') else 2 if item['class'] in ROOM_NAME else 1
    return -(item['area'] * boost if item['tall'] else 0)


rooms = []
for o in bpy.data.objects:
    if not o.name.startswith('floor_') or 'room' not in o.keys():
        continue
    r = o['room']
    lo, hi = world_box(o)
    rooms.append({'id': prop(r, 'archiId', o.name[6:]), 'label': prop(r, 'label'), 'type': prop(r, 'type'),
                  'height': float(prop(r, 'height', 2600) or 2600) / 1000, 'lo': lo, 'hi': hi, 'items': []})

items_root = bpy.data.objects.get('items')
# the first placement of each product sits under 'items'; the others are collection instances
instances = [o for o in bpy.context.scene.objects
             if o.instance_type == 'COLLECTION' and o.instance_collection and not o.hide_render]
for o in [*(items_root.children if items_root else []), *instances]:
    cls = str(prop(o, 'semanticClass')).lower()
    if not prop(o, 'id') or cls in SKIP:
        continue
    lo, hi = world_box(o)
    c = (lo + hi) / 2
    front = (o.matrix_world.to_3x3() @ Vector((0, -1, 0)))   # products face their local -Y (sofa -> coffee table)
    front.z = 0
    # smallest room around it: an outer hall's box holds the rooms inside it too
    room = min((r for r in rooms if r['lo'].x <= c.x <= r['hi'].x and r['lo'].y <= c.y <= r['hi'].y),
               key=lambda r: (r['hi'].x - r['lo'].x) * (r['hi'].y - r['lo'].y), default=None)
    if room is None:
        continue
    room['items'].append({'id': prop(o, 'id'), 'placement': o.name, 'materials': material_names(o),
                          'name': prop(o, 'productName'), 'class': kind(o, cls),
                          'category': prop(o, 'categoryLabelKo'), 'area': (hi.x - lo.x) * (hi.y - lo.y),
                          'tall': (hi.z - lo.z) * SCALE > 0.3, 'lo': lo, 'hi': hi,
                          'grounded': (lo.z - room['lo'].z) * SCALE < 0.4,
                          'front': [round(front.x, 3), 0.0, round(-front.y, 3)] if front.length > 1e-6 else None})

out = []
counts = {}
for r in sorted(rooms, key=lambda r: -(r['hi'].x - r['lo'].x) * (r['hi'].y - r['lo'].y)):
    if not r['items']:
        continue                              # corridors, balconies without furniture: no tour stop
    if len(r['items']) == 1 and r['items'][0]['class'] not in ROOM_NAME:
        continue                              # a lone wall board or plant: no tour stop
    # a product spread over most of the room is a finish (an office's 3,805 m2 '바닥재' item), not its furniture
    room_area = (r['hi'].x - r['lo'].x) * (r['hi'].y - r['lo'].y)
    # and it stands on the floor: an idea room's hanging acoustic panels made the camera look at the ceiling
    pieces = [i for i in r['items'] if i['area'] <= 0.5 * room_area and i['grounded']] \
        or [i for i in r['items'] if i['area'] <= 0.5 * room_area] or r['items']
    main = sorted(pieces, key=rank)[0]
    # the room type with the most standing furniture: an open office has one meeting table and many workstations
    votes = {}
    for i in pieces:
        if i['class'] in ROOM_NAME and i['tall']:
            votes[ROOM_NAME[i['class']]] = votes.get(ROOM_NAME[i['class']], 0) + i['area']
    if sum(i['class'] in ('desk', 'workstation') for i in pieces) >= 4:
        votes = {'업무 공간': 1}               # rows of desks: an office floor, not a study
    name = r['label'] or (max(votes, key=votes.get) if votes else ROOM_NAME.get(main['class'], '공간'))
    counts[name] = counts.get(name, 0) + 1
    rmin, rmax = web_box(r['lo'], r['hi'])
    mmin, mmax = web_box(main['lo'], main['hi'])
    # every standing product of the room for the viewer's 집기 list (click = zoom + info). size_mm is the model's
    # bounding box (width x depth x height), not a catalogue size. Finishes spread over the room are left out.
    listed = sorted((i for i in r['items'] if i['area'] <= 0.5 * room_area and (i['name'] or i['category'])),
                    key=lambda i: -i['area'])[:PIECE_CAP]
    plist = []
    for i in listed:
        pmin, pmax = web_box(i['lo'], i['hi'])
        plist.append({'id': i['id'], 'placement': i['placement'], 'materials': i['materials'],
                      'name': i['name'] or i['category'], 'category': i['category'], 'class': i['class'],
                      'min': pmin, 'max': pmax,
                      'size_mm': [round((pmax[0] - pmin[0]) * 1000 * REAL), round((pmax[2] - pmin[2]) * 1000 * REAL), round((pmax[1] - pmin[1]) * 1000 * REAL)]})
    out.append({
        'id': r['id'], 'name': name, 'height': r['height'], 'pieces': plist,
        'min': rmin, 'max': rmax,
        'main': {'id': main['id'], 'name': main['name'], 'category': main['category'], 'class': main['class'],
                 'min': mmin, 'max': mmax, 'front': main['front']},
        'items': len(r['items']),
    })
for name, n in counts.items():                # 침실, 침실 -> 침실 1, 침실 2
    if n > 1:
        k = 0
        for r in out:
            if r['name'] == name:
                k += 1
                r['name'] = f'{name} {k}'
WEB.mkdir(parents=True, exist_ok=True)
(WEB / 'scene_info.json').write_text(json.dumps({'version': 2, 'rooms': out}, ensure_ascii=False, indent=1))
print('SCENE_INFO', len(out), 'rooms', [r['name'] for r in out])
