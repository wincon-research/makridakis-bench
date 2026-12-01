"""Purged reliability fitting of the four ordinal CDF boundaries."""
import numpy as np
from scipy.special import logit
from validate import H,balance,report_prob
from refresh import components
from rewalk import prepare,apply

KNOTS=np.array([-3,-2,-1.35,-.7,0,.7,1.35,2,3])

def cdf_design(p,mirror=True):
    c=p.cumsum(-1)[...,:4]
    fixed=np.array([False,False,True,True])
    z=np.where(fixed,1-c,c) if mirror else c
    a=logit(z.clip(.01,.99))
    fb=np.exp(-.5*((a[...,None]-KNOTS)/.57)**2)
    fb=fb/(fb.sum(-1,keepdims=True)+1e-8)*(z*(1-z)*4)[...,None]
    if mirror:fb=fb*np.where(fixed,-1,1)[...,None]
    return c,fb

def stats(c,p,mask):
    op=(c[...,None]<=np.arange(4))-p
    f=p[0] if False else p
    return op

def calibration_fit(d,ix,p,mid,half=260,reg=.012,mode='mirror'):
    cp,f=cdf_design(p,mode=='mirror')
    y=d['c'][ix]
    act=(y[...,None]<=np.arange(4))-cp
    by=[]
    defs=((0,3),(1,2)) if mode=='mirror' else ((0,),(1,),(2,),(3,))
    for group in defs:
        gn=np.array(group);f0=f[...,gn,:]*((y>=0)[...,None,None])
        rr=act[...,gn]
        a=np.einsum('tnki,tnkj->tij',f0,f0)/(f0.shape[1]*len(group))
        z=np.einsum('tnki,tnk->ti',f0,rr)/(f0.shape[1]*len(group))
        by.append((gn,a,z))
    def coef(cut):
        active=ix+H<=cut
        if active.sum()<125:return np.zeros((4,len(KNOTS)))
        w=2.**((ix[active]-cut)/half);w/=w.sum()
        grid=np.zeros((4,len(KNOTS)))
        for g,a,z in by:
            bv=np.linalg.solve(np.einsum('i,ijk->jk',w,a[active])+reg*np.eye(len(KNOTS)),w@z[active]).clip(-.18,.18)
            grid[g]=bv
        return grid
    co=np.stack([coef(x) for x in ix])
    corr=np.einsum('tnki,tki->tnk',f,co)
    return corr,coef(mid)

def update_p(p,co,mode='mirror'):
    cp,f=cdf_design(p,mode=='mirror')
    co=np.asarray(co)
    ca=np.einsum('tnki,ki->tnk',f,co) if co.ndim==2 else co
    v=np.sort(np.maximum(.001,np.minimum(.999,cp+ca)),axis=-1)
    return balance(np.diff(np.concatenate([np.zeros_like(v[...,:1]),v,np.ones_like(v[...,:1])],axis=-1),axis=-1))

if __name__=='__main__':
    d,ix,b,h,t,n,f=components()
    root='/tmp/fit9'
    s=np.load(root+'/smooth_oof.npz')
    pr,src,co,cof=prepare(d,ix,b,h,t,n,f,s)
    T,N,S=[np.load(root+'/rolling/'+k) for k in ('tree_vol.npz','nn_vol.npz','smooth_oof.npz')]
    _p,_s,cr,_f=prepare(d,ix,b,h,T,N,f,S)
    p=apply(d,ix,pr,h,.25*co+.75*cr,src)
    report_prob(d,ix,p,'incumbent')
    for mode in ('mirror','plain'):
        for half in (75,260,950):
            for reg in (.006,.024):
                dv,q=calibration_fit(d,ix,p,len(d['logp'])-1,half,reg,mode)
                for a in (.30,.55,1.):
                    nm=f'{mode}_{half}_{reg}_{a}'
                    z=update_p(p,a*dv,mode)
                    report_prob(d,ix,z,nm)
                    np.save(f'/tmp/fit9/reliability_{nm}.npy',q*a)
