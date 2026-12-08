import numpy as np, igl, time
from multiprocessing import Pool
from samp import co,tri,reg,Cn,N,EPS,order,st
S=np.load('samp_scene.npz'); pick=S['pick']; pr=reg[pick]
ps=np.argsort(pr,kind='stable'); pick=pick[ps]; pr=pr[ps]; b=np.searchsorted(pr,np.arange(pr.max()+2))
def work(rs):
    out=[]
    for r in rs:
        pk=pick[b[r]:b[r+1]]
        if not len(pk): continue
        fs=order[st[r]:st[r+1]]; t=tri[fs]; used,inv=np.unique(t,return_inverse=True); V=co[used]; F=inv.reshape(-1,3)
        row=[]
        for e in EPS:
            q=np.concatenate([Cn[pk]+N[pk]*e,Cn[pk]-N[pk]*e]); row.append(igl.winding_number(V,F,q))
        out.append((r,pk,row))
    return out
if __name__=='__main__':
    t0=time.time(); nr=reg.max()+1
    big=np.argsort(-np.bincount(reg)); ch=[big[i::300] for i in range(300)]
    with Pool(11) as p: res=p.map(work,ch)
    # reassemble in pick order
    pos={int(f):i for i,f in enumerate(S['pick'])}
    out={e:np.zeros(2*len(S['pick'])) for e in EPS}; n=len(S['pick'])
    for c in res:
        for r,pk,row in c:
            idx=np.array([pos[int(f)] for f in pk])
            for e,w in zip(EPS,row):
                out[e][idx]=w[:len(pk)]; out[e][n+idx]=w[len(pk):]
    np.savez('samp_own.npz',**{f'w{e}':out[e] for e in EPS}); print('sec',time.time()-t0)
