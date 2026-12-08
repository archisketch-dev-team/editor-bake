import numpy as np, sys
L=np.load('labels.npz'); reg=L['reg']; area=L['area']; flip=L['flip']; sheet=L['sheet']
nr=reg.max()+1; RA=np.bincount(reg,area,nr); rf=np.bincount(reg,flip,nr)>0; rs=np.bincount(reg,sheet,nr)>0
S=np.load('samp_scene.npz'); pick=S['pick']; pr=reg[pick]; w=np.maximum(area[pick],1e-12)
def agg(x): return np.bincount(pr,w*x,nr)/np.maximum(np.bincount(pr,w,nr),1e-12)
Z=np.load('est.npz')
def run(F,B,tag):
    ref=np.median(F[F>0]) if (F>0).any() else 1
    best=None
    print(tag,'ref',ref)
    for ratio in (1.0,1.2,1.5,2.0,3.0):
        for ab in (0.0,0.05):
            fl=(B>ratio*F)&((B-F)>ab*ref)
            lo,hi=np.minimum(F,B),np.maximum(F,B)
            sh=(lo>0.25*hi)&(hi>0.05*ref)
            def rep(pred,truth,name):
                tp=(pred&truth).sum(); fp=(pred&~truth).sum(); fn=(~pred&truth).sum()
                a=lambda m:RA[m].sum()/RA.sum()
                return f'{name}: pred={pred.sum()} tp={tp} fp={fp} fn={fn} area tp={a(pred&truth):.4f} fp={a(pred&~truth):.4f} fn={a(~pred&truth):.4f}'
            print(f' ratio={ratio} ab={ab} ',rep(fl&~sh,rf&~rs,'flipOnly'),'|',rep(sh,rs,'sheet'))
for name,Fe,Be in (('direct',Z['Ef'],Z['Eb']),('sky_escape',Z['escf'],Z['escb']),('openness',Z['openf'],Z['openb']),('direct+sky',Z['Ef']/np.median(Z['Ef'][Z['Ef']>0])+Z['escf'],Z['Eb']/np.median(Z['Ef'][Z['Ef']>0])+Z['escb'])):
    run(agg(Fe),agg(Be),name)
