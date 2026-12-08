import numpy as np
L=np.load('labels.npz'); reg=L['reg']; area=L['area']; flip=L['flip']; sheet=L['sheet']
nr=reg.max()+1; RA=np.bincount(reg,area,nr); A_=RA/RA.sum(); cnt=np.bincount(reg)
rf=np.bincount(reg,flip,nr)>0; rs=np.bincount(reg,sheet,nr)>0; y=np.where(rs,2,np.where(rf,1,0))
S=np.load('samp_scene.npz'); pick=S['pick']; pr=reg[pick]; w=np.maximum(area[pick],1e-12); n=len(pick)
def agg(x): return np.bincount(pr,w*x,nr)/np.maximum(np.bincount(pr,w,nr),1e-12)
Z=np.load('est.npz')
def rule(F,B,ratio=1.5,ab=0.05):
    ref=np.median(F[F>0]); fl=(B>ratio*F)&((B-F)>ab*ref); lo,hi=np.minimum(F,B),np.maximum(F,B); sh=(lo>0.25*hi)&(hi>0.05*ref)
    return np.where(sh,2,np.where(fl,1,0))
print('all-normal baseline',A_[y==0].sum().round(4))
for nm,k in (('direct light','E'),('sky escape','esc'),('openness','open')):
    p=rule(agg(Z[k+'f']),agg(Z[k+'b'])); print(nm,'area agree',A_[p==y].sum().round(4),'region agree',(p==y).mean().round(3))
S_=np.load('samp_scene.npz'); 
for e in (0.005,0.02):
    d=agg(S_[f'w{e}'][:n])-agg(S_[f'w{e}'][n:]); p=np.where(d>0.3,1,0); print(f'scene winding eps{e}','area agree',A_[p==y].sum().round(4))
oof=np.load('oof.npy'); p=oof.argmax(1); print('ML hybrid (CV)','area agree',A_[p==y].sum().round(4))
# where ML misses: by region size and closedness
bad=np.load('badedges.npy')==0
for lo,hi in ((1,10),(10,100),(100,1000),(1000,10**5),(10**5,10**8)):
    m=(cnt>=lo)&(cnt<hi); mis=m&(p!=y)
    print(f'faces {lo}-{hi}: regions {m.sum()} area {A_[m].sum():.3f} miss-area {A_[mis].sum():.4f}  (truth flip-only miss {A_[mis&(y==1)].sum():.4f}, sheet miss {A_[mis&(y==2)].sum():.4f}, normal miss {A_[mis&(y==0)].sum():.4f})')
print('closed regions miss area',A_[bad&(p!=y)].sum().round(4),'of',A_[bad].sum().round(3))
