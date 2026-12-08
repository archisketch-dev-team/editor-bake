import numpy as np, sys
def components(n, e1, e2):
    lab = np.arange(n, dtype=np.int32)
    for _ in range(64):
        while True:
            nl = lab[lab]
            if (nl == lab).all(): break
            lab = nl
        la, lb = lab[e1], lab[e2]; diff = la != lb
        if not diff.any(): break
        lab[np.maximum(la[diff], lb[diff])] = np.minimum(la[diff], lb[diff])
    return lab
def parts_tri(co, tri, consistent=True):
    """orient_parts.parts equivalent for triangle meshes (0.01 mm weld, consistent winding edges)."""
    nf=len(tri)
    q = np.round((co - co.min(0)) / 1e-4).astype(np.int64)
    _, vid = np.unique((q[:, 0] << 40) | (q[:, 1] << 20) | q[:, 2], return_inverse=True)
    vid=vid.ravel().astype(np.int32); lv=vid[tri.ravel()]
    if not consistent:
        f0=np.repeat(lv.reshape(-1,3)[:,0],3)
        lab=components(vid.max()+1,f0,lv)
        _,fp=np.unique(lab[lv.reshape(-1,3)[:,0]],return_inverse=True); return fp.ravel()
    nl=len(lv); nvid=int(vid.max())+1
    nxt=np.arange(1,nl+1); nxt[2::3]-=3
    b=lv[nxt]; fwd=lv<b
    key=np.minimum(lv,b).astype(np.int64)*nvid+np.maximum(lv,b)
    o=np.argsort(key,kind='stable'); key=key[o]
    same=key[1:]==key[:-1]
    first=np.r_[True,~same]
    two=np.flatnonzero(first[:-1]&same&np.r_[~same[1:],True])
    ds=fwd[o]; ok=ds[two]!=ds[two+1]
    c1,c2=o[two[ok]],o[two[ok]+1]
    lab=components(nf,(c1//3).astype(np.int32),(c2//3).astype(np.int32))
    _,fp=np.unique(lab,return_inverse=True); return fp.ravel()
def areas(co,tri):
    a=co[tri[:,1]]-co[tri[:,0]]; b=co[tri[:,2]]-co[tri[:,0]]
    return 0.5*np.linalg.norm(np.cross(a,b),axis=1)
if __name__=='__main__':
    A=np.load('nf.npz'); B=np.load('combined.npz')
    co,tri=A['co'],A['tri']
    flip=(tri[:,1]!=B['tri'][:,1]); sheet=B['lm_sheet'].astype(bool)
    assert (np.sort(tri,1)==np.sort(B['tri'],1)).all()
    reg=parts_tri(co,tri,True); ar=areas(co,tri); nr=reg.max()+1
    fr=np.bincount(reg,flip,nr)/np.bincount(reg); sr=np.bincount(reg,sheet,nr)/np.bincount(reg)
    print('regions',nr,'flip faces',flip.sum(),'sheet faces',sheet.sum(),'flip area',ar[flip].sum()/ar.sum(),'sheet area',ar[sheet].sum()/ar.sum())
    print('mixed flip regions',((fr>0)&(fr<1)).sum(),'flipped regions',(fr==1).sum(),'mixed sheet',((sr>0)&(sr<1)).sum(),'sheet regs',(sr==1).sum())
    np.savez('labels.npz',reg=reg,flip=flip,sheet=sheet,area=ar)
