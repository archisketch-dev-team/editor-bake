import numpy as np, json, time, open3d as o3d
A=np.load('nf.npz'); S=np.load('samp_scene.npz'); occ=np.load('occ.npz')
co=A['co']; tri=A['tri']; pick=S['pick']
lights=json.load(open('lights.json'))
V=np.concatenate([co,occ['V']]).astype(np.float32); F=np.concatenate([tri,occ['F']+len(co)]).astype(np.uint32)
t0=time.time()
sc=o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.core.Tensor(V),o3d.core.Tensor(F)); print('bvh',time.time()-t0,flush=True)
P0,P1,P2=co[tri[pick,0]],co[tri[pick,1]],co[tri[pick,2]]
N=np.cross(P1-P0,P2-P0); N/=np.linalg.norm(N,axis=1,keepdims=True); C=(P0+P1+P2)/3
EPS=0.02
def occluded(o,d,tmax):
    r=np.concatenate([o,d],1).astype(np.float32)
    h=sc.cast_rays(o3d.core.Tensor(r))['t_hit'].numpy()
    return h<tmax
def hit_t(o,d):
    r=np.concatenate([o,d],1).astype(np.float32)
    return sc.cast_rays(o3d.core.Tensor(r))['t_hit'].numpy()
# lights
LP=[];LN=[];LU=[];LV=[];LW=[];LE=[]
for l in lights:
    M=np.array(l['M']); LP.append(M[:3,3]); z=M[:3,2]/np.linalg.norm(M[:3,2]); LN.append(-z)
    LU.append(M[:3,0]); LV.append(M[:3,1]); LW.append((l['size'],l['size_y'] if l['shape']=='RECTANGLE' else l['size'])); LE.append(l['energy'])
LP,LN,LU,LV,LW,LE=map(np.array,(LP,LN,LU,LV,LW,LE))
rng=np.random.default_rng(1)
def direct(pts,nrm,S=2):
    """irradiance on side with normal nrm at pts from area lights (shadow-tested), per point"""
    E=np.zeros(len(pts))
    for li in range(len(LP)):
        for s in range(S):
            u,v=rng.uniform(-.5,.5,2)
            lp=LP[li]+LU[li]*u*LW[li,0]+LV[li]*v*LW[li,1]
            d=lp-pts; r2=(d**2).sum(1); r=np.sqrt(r2); d/=r[:,None]
            cs=(d*nrm).sum(1); cl=-(d*LN[li]).sum(1)
            m=(cs>0.02)&(cl>0.02)
            if not m.any(): continue
            idx=np.flatnonzero(m)
            oc=occluded(pts[idx]+nrm[idx]*0.0,d[idx],r[idx]*0.999)
            E[idx[~oc]]+=LE[li]/np.pi*cs[idx[~oc]]*cl[idx[~oc]]/r2[idx[~oc]]/S
    return E
def cosdirs(nrm,k):
    t=np.cross(nrm,np.where(np.abs(nrm[:,2:3])<0.9,[[0,0,1]],[[1,0,0]])); t/=np.linalg.norm(t,axis=1,keepdims=True); b=np.cross(nrm,t)
    out=[]
    for i in range(k):
        u1,u2=rng.random(len(nrm)),rng.random(len(nrm)); r=np.sqrt(u1); ph=2*np.pi*u2
        out.append(t*(r*np.cos(ph))[:,None]+b*(r*np.sin(ph))[:,None]+nrm*np.sqrt(1-u1)[:,None])
    return out
def sky(pts,nrm,k=16):
    esc=np.zeros(len(pts)); up=np.zeros(len(pts))
    for d in cosdirs(nrm,k):
        h=hit_t(pts,d); esc+=np.isinf(h)
        h2=h  # also reach-limited openness
        up+=np.where(np.isinf(h),1.0,np.minimum(h,20.0)/20.0)
    return esc/k, up/k
if __name__=='__main__':
    res={}
    for side,sg in (('f',1.0),('b',-1.0)):
        nr=N*sg; p=C+nr*EPS
        ts=time.time(); E=np.zeros(len(p)); es=np.zeros(len(p)); op=np.zeros(len(p))
        for i in range(0,len(p),20000):
            sl=slice(i,i+20000); E[sl]=direct(p[sl],nr[sl]); es[sl],op[sl]=sky(p[sl],nr[sl])
        print(side,'sec',time.time()-ts,flush=True)
        res['E'+side]=E; res['esc'+side]=es; res['open'+side]=op
    np.savez('est.npz',**res)
