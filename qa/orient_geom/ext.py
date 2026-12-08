import bpy, numpy as np, sys
out=sys.argv[-1]
o=bpy.data.objects['Furniture_High']; me=o.data
nf=len(me.polygons)
co=np.empty(len(me.vertices)*3,np.float32); me.vertices.foreach_get('co',co)
lv=np.empty(len(me.loops),np.int32); me.loops.foreach_get('vertex_index',lv)
ls=np.empty(nf,np.int32); me.polygons.foreach_get('loop_start',ls)
lt=np.empty(nf,np.int32); me.polygons.foreach_get('loop_total',lt)
assert (lt==3).all() and (ls==np.arange(nf)*3).all()
d={'co':co.reshape(-1,3),'tri':lv.reshape(-1,3)}
mi=np.empty(nf,np.int32); me.polygons.foreach_get('material_index',mi); d['mat']=mi
for n,dt in (('lm_piece',np.int32),('lamp_mask',np.int32),('lm_oriented',np.int8),('lm_buried',np.int8),('lm_sheet',np.int8)):
    a=me.attributes.get(n)
    if a:
        b=np.empty(nf,dt); a.data.foreach_get('value',b); d[n]=b
uv=np.empty(len(me.loops)*2,np.float32); me.uv_layers['UVMap'].data.foreach_get('uv',uv); d['uv']=uv.reshape(-1,3,2)
print({k:v.shape for k,v in d.items()}, np.array(o.matrix_world))
mats=[s.material.name if s.material else '' for s in o.material_slots]
np.savez(out,**d,matnames=np.array(mats))
