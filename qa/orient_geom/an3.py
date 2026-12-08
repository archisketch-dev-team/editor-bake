import numpy as np
from samp import reg,area
L=np.load('labels.npz'); flip=L['flip']; sheet=L['sheet']
nr=reg.max()+1; RA=np.bincount(reg,area,nr); rf=np.bincount(reg,flip,nr)>0; rs=np.bincount(reg,sheet,nr)>0
S=np.load('samp_scene.npz'); pick=S['pick']; pr=reg[pick]; n=len(pick); w=np.maximum(area[pick],1e-12)
def agg(x): return np.bincount(pr,w*x,nr)/np.maximum(np.bincount(pr,w,nr),1e-12)
O=np.load('samp_own.npz')
for e in (0.005,0.02):
    sf,sb=S[f'w{e}'][:n],S[f'w{e}'][n:]; of,ob=O[f'w{e}'][:n],O[f'w{e}'][n:]
    F,B=agg(sf),agg(sb)
    d=F-B
    print('eps',e)
    for name,m in (('normal',~rf&~rs),('flip',rf&~rs),('sheet',rs&~rf),('flip+sheet',rs&rf)):
        print(f'  {name:10s} n={m.sum():6d} F q10/50/90 {np.percentile(F[m],[10,50,90]).round(2)}  B {np.percentile(B[m],[10,50,90]).round(2)}  F-B {np.percentile(d[m],[10,50,90]).round(2)}')
    # simple rule: flip if F-B > t
    for t in (0.1,0.2,0.3,0.5):
        pred=d>t
        tp=(pred&rf&~rs); fp=(pred&~rf&~rs); fn=(~pred&rf&~rs)
        print(f'   t={t} pred={pred.sum()} nonsheet: tp={tp.sum()} fp={fp.sum()} fn={fn.sum()}  area tp={RA[tp].sum()/RA.sum():.4f} fp={RA[fp].sum()/RA.sum():.4f} fn={RA[fn].sum()/RA.sum():.4f}  (all flip area {RA[rf&~rs].sum()/RA.sum():.4f})')
