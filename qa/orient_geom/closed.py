import numpy as np
A=np.load('nf.npz'); L=np.load('labels.npz'); co,tri=A['co'],A['tri']; reg=L['reg']
q=np.round((co-co.min(0))/1e-4).astype(np.int64)
_,vid=np.unique((q[:,0]<<40)|(q[:,1]<<20)|q[:,2],return_inverse=True); vid=vid.ravel().astype(np.int64)
lv=vid[tri.ravel()]; nl=len(lv); nvid=vid.max()+1
nxt=np.arange(1,nl+1); nxt[2::3]-=3; b=lv[nxt]
key=np.minimum(lv,b)*nvid+np.maximum(lv,b)
u,inv,cnt=np.unique(key,return_inverse=True,return_counts=True)
bad=cnt[inv]!=2                                  # corner on a non-manifold/boundary edge
nr=reg.max()+1
badr=np.bincount(reg[np.arange(nl)//3],bad,nr)
print('closed regions',(badr==0).sum(),'of',nr)
np.save('badedges.npy',badr)
