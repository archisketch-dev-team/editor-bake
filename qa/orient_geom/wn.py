import numpy as np, igl, time, sys
from multiprocessing import Pool
A=np.load('nf.npz'); L=np.load('labels.npz')
co=A['co'].astype(np.float64); tri=A['tri'].astype(np.int64); reg=L['reg']; area=L['area'].astype(np.float64)
K=int(sys.argv[1]) if len(sys.argv)>1 else 32
EPS=[float(x) for x in (sys.argv[2] if len(sys.argv)>2 else '0.005').split(',')]
order=np.argsort(reg,kind='stable'); cnt=np.bincount(reg); st=np.r_[0,np.cumsum(cnt)]
def work(rs):
    out=[]
    rng=np.random.default_rng(rs[0])
    for r in rs:
        fs=order[st[r]:st[r+1]]
        t=tri[fs]; used,inv=np.unique(t,return_inverse=True); V=co[used]; F=inv.reshape(-1,3).astype(np.int64)
        a=area[fs]
        k=min(K,len(fs))
        if len(fs)>k:
            p=a/a.sum() if a.sum()>0 else None
            pick=rng.choice(len(fs),k,replace=False,p=p) if p is not None and (p>0).sum()>=k else rng.choice(len(fs),k,replace=False)
        else: pick=np.arange(len(fs))
        P0,P1,P2=V[F[pick,0]],V[F[pick,1]],V[F[pick,2]]
        n=np.cross(P1-P0,P2-P0); nn=np.linalg.norm(n,axis=1,keepdims=True); ok=nn[:,0]>1e-12
        n=n[ok]/nn[ok]; c=((P0+P1+P2)/3)[ok]; w=a[pick][ok]
        if len(c)==0: out.append((r,)+(np.nan,)*(2*len(EPS))); continue
        res=[]
        for e in EPS:
            q=np.concatenate([c+n*e,c-n*e]); wn=igl.winding_number(V,F,q)
            f,b=wn[:len(c)],wn[len(c):]
            res+= [np.average(f,weights=w),np.average(b,weights=w)]
        out.append((r,)+tuple(res))
    return out
if __name__=='__main__':
    t0=time.time(); nr=len(cnt)
    big=np.argsort(-cnt); chunks=[big[i::200] for i in range(200)]
    with Pool(11) as p: res=p.map(work,chunks,chunksize=1)
    R=np.array([x for c in res for x in c]); R=R[np.argsort(R[:,0])]
    np.save(f'wn_K{K}.npy',R[:,1:]); print('sec',time.time()-t0)
