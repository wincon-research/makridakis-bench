import numpy as np

def components(P,m):
    # input batch, horizon, expert; trend estimated across equal seasonal phases
    n,h,k=P.shape
    if h<=m:
        return np.broadcast_to(P.mean(1,keepdims=True),P.shape),P-P.mean(1,keepdims=True),np.zeros_like(P),np.zeros_like(P)
    t=np.arange(h,dtype='d')
    f=np.arange(h,dtype=int)%m
    d=P[:,m:]-P[:,:h-m]
    sl=np.median(d,axis=1)*(.85 if h-m<4 else 1.)
    trend=(t[None,:,None]-(m-1)/2)/m*sl[:,None,:]
    base=P-trend
    nc=np.bincount(f)
    shape=(base.swapaxes(1,2)@(f[:,None]==np.arange(m)[None,:]))/nc
    shape=shape.swapaxes(1,2)
    loc=shape.mean(1,keepdims=True)
    re=base-shape[:,f]
    return np.broadcast_to(loc,P.shape),(shape-loc)[:,f],trend,re

def combine(P,g,ms,w_l,w_s,w_t,ws=None,coef=None):
    rd=[]; i=0
    for P0,g0,m in zip(P,g,ms):
        pc=components(P0[None],m)
        p=(pc[0][0]@w_l[g0]+pc[1][0]@w_s[g0]+pc[2][0]@w_t[g0]+pc[3][0]@(w_t[g0] if ws is None else ws[g0]))
        rd.append(p)
    return rd
