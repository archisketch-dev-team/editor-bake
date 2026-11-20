"""Delete zero-area faces (< 1e-4 units^2) of Space_Lightmap in a space unwrap blend, in place.
Other faces and their UVs stay as they are (was applied by hand to space_unwrap.blend on 11-11).
Run: blender -b --python space_drop_flat.py -- <space_unwrap.blend>"""
import sys
import bmesh
import bpy

path = sys.argv[sys.argv.index('--') + 1]
bpy.ops.wm.open_mainfile(filepath=path)
# LOD0 export can leave the HDRI scene active. Save the working copy in the bake scene.
bpy.context.window.scene = bpy.data.scenes['Scene']
o = bpy.data.objects['Space_Lightmap']
bm = bmesh.new()
bm.from_mesh(o.data)
flat = [f for f in bm.faces if f.calc_area() < 1e-4]
print('DROP_FLAT', len(flat), 'of', len(bm.faces), [f.index for f in flat][:20], flush=True)
if flat:
    bmesh.ops.delete(bm, geom=flat, context='FACES')
    bm.to_mesh(o.data)
bm.free()
bpy.ops.wm.save_mainfile()
