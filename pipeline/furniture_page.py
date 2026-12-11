"""Prepare one page's receivers and use linked geometry for repeated furniture casters."""
from collections import defaultdict
import json
from pathlib import Path

import bpy
from mathutils import Matrix
import numpy as np

from orient_probe import _copy, _face_uv, _release, _trim


def original_placements(scene, report_path, labels, counts):
    """The unwrap report lists source objects in the order of the joined mesh's lm_piece IDs."""
    if not report_path:
        return {}
    try:
        report = json.loads(Path(report_path).read_text())
        if any(label < 0 or count > report[int(label)]['faces_out'] for label, count in zip(labels, counts)):
            return {}
        pieces = {report[int(label)]['name']: index for index, label in enumerate(labels)}
    except (OSError, ValueError, TypeError, IndexError, KeyError):
        return {}

    placements = {}
    for instance in scene.objects:
        collection = instance.instance_collection
        if not instance.hide_render or instance.instance_type != 'COLLECTION' or collection is None:
            continue
        transform = instance.matrix_world @ Matrix.Translation(-collection.instance_offset)
        for source in collection.all_objects:
            piece = pieces.get(f'{instance.name}:{source.name}')
            if piece is None or source.type != 'MESH':
                continue
            if any(mod.show_render != mod.show_viewport
                   or (mod.show_render and mod.type not in {'EDGE_SPLIT', 'WEIGHTED_NORMAL'})
                   for mod in source.modifiers):
                continue
            if any(slot.link != 'DATA' or slot.material is None or not slot.material.use_nodes
                   or 'BAKE_WHITE' not in slot.material.node_tree.nodes for slot in source.material_slots):
                continue
            placements[piece] = (source, transform @ source.matrix_world)
    return placements


class FurniturePage:
    def __init__(self, obj, uv, report_path=None):
        self.obj = obj
        self.uv = uv
        mesh = obj.data
        u, v = _face_uv(mesh, uv)
        self.tiles = (1001 + np.floor(u) + 10 * np.floor(v)).astype(np.int32)
        del u, v
        pieces = mesh.attributes.get('lm_piece')
        if pieces is None:
            raise ValueError('Page baking requires the furniture placement labels (lm_piece)')
        piece = np.empty(len(mesh.polygons), np.int32)
        pieces.data.foreach_get('value', piece)
        labels, ids = np.unique(piece, return_inverse=True)
        self.pieces = ids.astype(np.int32)
        self.counts = np.bincount(self.pieces)
        self.placements = original_placements(bpy.context.scene, report_path, labels, self.counts)
        centres = np.empty((len(mesh.polygons), 3), np.float32)
        mesh.polygons.foreach_get('center', centres.ravel())
        matrix = np.asarray(obj.matrix_world, np.float32)
        centres = centres @ matrix[:3, :3].T + matrix[:3, 3]
        self.lo = np.full((len(self.counts), 3), np.inf, np.float32)
        self.hi = np.full_like(self.lo, -np.inf)
        np.minimum.at(self.lo, self.pieces, centres)
        np.maximum.at(self.hi, self.pieces, centres)
        del centres
        _release(mesh)

    def faces(self, page, reach):
        receiver = self.tiles == page
        receiver_count = np.count_nonzero(receiver)
        if not receiver_count:
            raise ValueError(f'No furniture faces in atlas page {page}')
        page_counts = np.bincount(self.pieces[receiver], minlength=len(self.counts))
        distance = np.full(len(self.counts), np.inf, np.float32)
        for piece in np.flatnonzero(page_counts):
            gap = np.maximum(np.maximum(self.lo - self.hi[piece], self.lo[piece] - self.hi), 0)
            np.minimum(distance, np.einsum('ij,ij->i', gap, gap), out=distance)
        casters = np.zeros(len(self.counts), bool)
        # Dense pages need more room for the receivers, their back faces and Cycles.
        remaining = max(0, min(1_500_000, 2_200_000 - receiver_count))
        for piece in np.argsort(distance, kind='stable'):
            if distance[piece] > reach ** 2:
                break
            count = self.counts[piece] - page_counts[piece]
            if count <= remaining:
                casters[piece] = True
                remaining -= count
        return np.flatnonzero(receiver), np.flatnonzero(casters[self.pieces] & ~receiver)

    def link(self, scene, faces, name):
        model = self.obj
        mesh = _copy(model.data, faces, self.uv, name, back=False, attrs=True)
        copy = bpy.data.objects.new(name, mesh)
        copy.matrix_world = model.matrix_world
        scene.collection.objects.link(copy)
        return copy

    def link_casters(self, scene, faces):
        # Moving a receiving piece out of the page would change its atlas. Only substitute
        # entire caster placements that already share an original collection object.
        pieces = self.pieces[faces]
        counts = np.bincount(pieces, minlength=len(self.counts))
        grouped = defaultdict(list)
        for piece in np.flatnonzero((counts == self.counts) & (counts > 0)):
            if piece in self.placements:
                source, transform = self.placements[piece]
                grouped[source].append((piece, transform))

        objects = []
        meshes = []
        shared_pieces = []
        try:
            depsgraph = bpy.context.evaluated_depsgraph_get()
            for source, placements in grouped.items():
                if len(placements) < 2:
                    continue
                mesh = bpy.data.meshes.new_from_object(source.evaluated_get(depsgraph),
                                                       preserve_all_data_layers=True, depsgraph=depsgraph)
                stored_faces = len(mesh.polygons)
                if not 0 < stored_faces < sum(counts[piece] for piece, _ in placements):
                    bpy.data.meshes.remove(mesh)
                    continue
                meshes.append(mesh)
                for piece, transform in placements:
                    obj = bpy.data.objects.new('BAKE_CASTER_INSTANCE', mesh)
                    objects.append(obj)
                    obj.matrix_world = transform
                    scene.collection.objects.link(obj)
                    shared_pieces.append(piece)
            remaining = faces[~np.isin(pieces, shared_pieces)] if shared_pieces else faces
            if len(remaining):
                objects.append(self.link(scene, remaining, 'BAKE_PAGE_CASTERS'))
            if shared_pieces:
                print('BAKE_SHARED_CASTERS', len(shared_pieces), 'placements',
                      len(meshes), 'meshes', len(faces) - len(remaining), 'prepared faces replaced by',
                      sum(len(mesh.polygons) for mesh in meshes), 'stored faces', flush=True)
            return objects
        except BaseException:
            self.clear(objects, meshes)
            raise

    @staticmethod
    def clear(objects, extra_meshes=()):
        meshes = {obj.data for obj in objects}.union(extra_meshes)
        for obj in reversed(objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in meshes:
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        _trim()
