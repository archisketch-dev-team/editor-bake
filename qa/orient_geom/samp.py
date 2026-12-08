import numpy as np, igl, time, sys
from multiprocessing import Pool
A=np.load('nf.npz'); L=np.load('labels.npz')
co=A['co'].astype(np.float64); tri=A['tri'].astype(np.int64); reg=L['reg']; area=L['area'].astype(np.float64)
nr=reg.max()+1; K=16; EPS=(0.005,0.02)
order=np.argsort(reg,kind='stable'); cnt=np.bincount(reg); st=np.r_[0,np.cumsum(cnt)]
P0,P1,P2=co[tri[:,0]],co[tri[:,1]],co[tri[:,2]]
N=np.cross(P1-P0,P2-P0); nn=np.linalg.norm(N,axis=1); ok=nn>1e-12; N[ok]/=nn[ok][:,None]; Cn=(P0+P1+P2)/3
# area-weighted sample of up to K faces per region (exponential race)
rng=np.random.default_rng(0)
key=rng.exponential(size=len(tri))/np.maximum(area,1e-12)
o=np.lexsort((key,reg)); rs=reg[o]; s0=np.r_[0,np.flatnonzero(np.diff(rs))+1]
rank=np.arange(len(o))-np.repeat(s0,np.diff(np.r_[s0,len(o)]))
pick=o[(rank<K)&ok[o]]
def wR(chunk):
    out=[]
    for r in chunk:
        ps=pick[reg[pick]==r] if False else None
    return out
if __name__=='__main__':
    t0=time.time()
    pr=reg[pick]; print('samples',len(pick))
    # scene winding
    res={}
    for e in EPS:
        q=np.concatenate([Cn[pick]+N[pick]*e,Cn[pick]-N[pick]*e])
        w=np.empty(len(q))
        for i in range(0,len(q),400000):
            w[i:i+400000]=igl.fast_winding_number(co,tri,q[i:i+400000]); print(e,i,time.time()-t0,flush=True)
        res[e]=w
    np.savez('samp_scene.npz',pick=pick,**{f'w{e}':res[e] for e in EPS})
    print('sec',time.time()-t0)
