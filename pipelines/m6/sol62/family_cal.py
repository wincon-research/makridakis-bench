"""Empirical information pooling across independently built forecast families."""
import numpy as np
from validate import H,rps,balance,report_prob
from refresh import components,raw
from neural import horizon_blend
from online_bias import previous_predictions

def parts(p):
    a=.5*(p+p[...,::-1])
    return a,p-a

def design(p, sources):
    ev,od=parts(p)
    return np.stack([delta for a in sources for delta in (parts(a)[0]-ev,parts(a)[1]-od)],axis=-1)

def orders(d,ix,p,design):
    c=d['c'][ix]
    err=(c[...,None]<=np.arange(4))-p.cumsum(-1)[...,:4]
    delta=design.cumsum(-2)[...,:4,:]
    ar=(delta*(c>=0)[...,None,None]).reshape(len(ix),-1,delta.shape[-1])
    ms=np.einsum('tni,tnj->tij',ar,ar)/ar.shape[1]
    rhs=np.einsum('tni,tn->ti',ar,err.reshape(len(ix),-1))/ar.shape[1]
    return ms,rhs

def estimate_family(A,B,ix,cut,half=500,reg=.002):
    m=ix+H<=cut
    if m.sum()<125:return np.zeros(B.shape[-1])
    w=2.**((ix[m]-cut)/half); w/=w.sum()
    ma=np.einsum('i,ijk->jk',w,A[m])+reg*np.eye(B.shape[-1])
    bb=w@B[m]
    return np.linalg.solve(ma,bb).clip(-.32,.32)

def family_adjust(p,sources,coef):
    return balance(np.maximum(p+np.einsum('taqk,k->taq',design(p,sources),coef),1e-7))

if __name__=='__main__':
    d,ix,b,h,t,n,f=components(); nn=horizon_blend(n['10'],n['5'],n['18']); p=previous_predictions(d,ix,b,h,t,n,f)
    src=(b,h,t['50'],nn,f)
    dt=design(p,src);A,B=orders(d,ix,p,dt)
    report_prob(d,ix,p,'incumbent')
    for half in (65,160,450,2000):
        for reg in (.0007,.002,.006):
            v=np.stack([estimate_family(A,B,ix,t,half,reg) for t in ix])
            dv=np.einsum('tnqk,tk->tnq',dt,v)
            for s in (.38,.75,1.):
                pred=balance(np.maximum(p+s*dv,1e-7))
                tag=f'{half} {reg} {s}'
                report_prob(d,ix,pred,tag)
                if s==.75:
                    np.save(f'/tmp/fit5/family_{half}_{reg}.npy',s*estimate_family(A,B,ix,len(d['logp'])-1,half,reg))

def pooled_probability(p,sources,coef):
    sources=np.stack(sources)
    w=np.array([.72*.23,.72*.30,.72*.23,.72*.24,.28])
    arithmetic=np.einsum('i,itnk->tnk',w,sources)
    geometric=np.exp(np.einsum('i,itnk->tnk',w,np.log(sources.clip(1e-8))))
    geometric/=geometric.sum(-1,keepdims=True)
    corr=np.einsum('taqk,k->taq',design(p,sources),coef)
    return balance(np.maximum(p+corr+geometric-arithmetic,1e-7))
