import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
A=np.load('nf.npz'); L=np.load('labels.npz'); reg=L['reg']; area=L['area']; flip=L['flip']; sheet=L['sheet']
nr=reg.max()+1; RA=np.bincount(reg,area,nr); rf=np.bincount(reg,flip,nr)>0; rs=np.bincount(reg,sheet,nr)>0
S=np.load('samp_scene.npz'); pick=S['pick']; n=len(pick); pr=reg[pick]; w=np.maximum(area[pick],1e-12)
def agg(x): return np.bincount(pr,w*x,nr)/np.maximum(np.bincount(pr,w,nr),1e-12)
Z=np.load('est.npz'); O=np.load('samp_own.npz')
feat={}
for k in ('E','esc','open'):
    f,b=agg(Z[k+'f']),agg(Z[k+'b']); feat[k+'f']=f; feat[k+'b']=b; feat[k+'d']=f-b; feat[k+'r']=np.log((f+1e-4)/(b+1e-4)); feat[k+'mx']=np.maximum(f,b)
for e in (0.005,0.02):
    sf,sb=S[f'w{e}'][:n],S[f'w{e}'][n:]; of,ob=O[f'w{e}'][:n],O[f'w{e}'][n:]
    feat[f'sf{e}']=agg(sf); feat[f'sb{e}']=agg(sb); feat[f'of{e}']=agg(of); feat[f'ob{e}']=agg(ob)
cnt=np.bincount(reg); feat['logn']=np.log(cnt); feat['logA']=np.log(RA+1e-9); feat['bad']=np.load('badedges.npy')/cnt
tri=A['tri']; co=A['co']
for ax,name in enumerate('xyz'):
    pass
mat=A['mat']; feat['mat']=np.bincount(reg,mat,nr)/cnt  # crude
lmp=A['lm_piece']; grp=(np.bincount(reg,lmp,nr)/cnt).astype(np.int64)
c=co[tri].mean(1); 
for ax,name in enumerate('xyz'): feat['c'+name]=np.bincount(reg,c[:,ax],nr)/cnt
X=np.column_stack([feat[k] for k in feat]); names=list(feat)
y=np.where(rs,2,np.where(rf,1,0))   # 0 normal, 1 flip-only, 2 sheet(any)
oof=np.zeros((nr,3))
for tr,te in GroupKFold(5).split(X,y,grp):
    m=HistGradientBoostingClassifier(max_iter=200,learning_rate=0.08,class_weight=None).fit(X[tr],y[tr],sample_weight=np.sqrt(RA[tr]/RA.mean()+1))
    oof[te]=m.predict_proba(X[te])
np.save('oof.npy',oof)
pred=oof.argmax(1); A_=RA/RA.sum()
print('region acc',(pred==y).mean(),'area acc',A_[pred==y].sum())
print('confusion (area share) rows=truth cols=pred'); 
for t in range(3): print([round(A_[(y==t)&(pred==p)].sum(),4) for p in range(3)])
# triage: certain normal
for th in (0.9,0.95,0.98,0.99,0.995):
    cert=oof[:,0]>th
    wrong=cert&(y!=0)
    print(f'cert normal p>{th}: regions {cert.sum()} area {A_[cert].sum():.3f} faces {cnt[cert].sum()/cnt.sum():.3f}  wrong area {A_[wrong].sum():.5f} (flip {A_[cert&(y==1)].sum():.5f} sheet {A_[cert&(y==2)].sum():.5f})')
