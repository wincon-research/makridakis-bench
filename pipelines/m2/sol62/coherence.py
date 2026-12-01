"""Soft cross-series relationships validated on older, fully observed slices."""
import numpy as np
from scipy.optimize import nnls
from harness import group

def _fit(A,x,w,ridge=.012):
    W=np.sqrt(w)/x
    AA=A*W[:,None]
    zz=np.vstack([AA,np.eye(A.shape[1])*np.sqrt(ridge)])
    tt=np.r_[x*W,np.zeros(A.shape[1])]
    return nnls(zz,tt,maxiter=80)[0]

def reconcile(rs,ps,strength=0.5):
    # Use observed level constraints only if the relation predicts each
    # series well in chronology when evaluated using observed peer levels.
    result={}
    for i,r in enumerate(rs):
        if i not in ps:continue
        group_=group(r)
        if group_ in ('UNSPECIFIED','macroeconomic','paper-us','paper-eu','pharma-rx'):
            result[i]=ps[i];continue
        peers=[j for j,t in enumerate(rs) if i!=j and j in ps and group(t)==group_ and t['s']==r['s'] and t['horizon']==r['horizon']]
        if not peers:
            result[i]=ps[i];continue
        s=r['s'];n=len(r['y'])
        min_n=max(28,2*s+5,min(n,4*s)//2)
        ids=[j for j in peers if len(rs[j]['y'])>=min_n]
        if n<min_n or not ids:
            result[i]=ps[i];continue
        use=min([n,8*s]+[len(rs[j]['y']) for j in ids])
        x=np.array(r['y'][-use:])
        a=np.stack([rs[j]['y'][-use:] for j in ids],axis=-1)
        if not (np.isfinite(x).all() and (x>0).all() and np.isfinite(a).all() and (a>0).all()):
            result[i]=ps[i];continue
        tt=np.arange(-use+1,1)
        med=np.median(a[-s:],axis=0)
        xm=np.median(x[-s:])
        a=a/med;x=x/xm
        wt=np.exp2(tt/(s*2.2));wt/=wt.sum()
        h=r['horizon']
        coef=_fit(a[:-s],x[:-s],wt[:-s]*len(x),ridge=.055)
        est=a[-s:]@coef
        ns=np.mean(np.abs(est/x[-s:]-1))
        d=np.std(np.diff(np.log(x)))
        # Stable relations with noisy month-to-month common movements are informative.
        w=np.clip((.11-ns)/.107,0,1)*np.clip(d/.115,.25,1)
        if not w:
            result[i]=ps[i];continue
        coef=_fit(a,x,wt*len(x),ridge=.10)
        hist=a@coef
        prior=np.median(np.log(x[-s:]/hist[-s:]))
        pp=xm*np.exp(prior)*np.stack([ps[j]/med[e] for e,j in enumerate(ids)],axis=-1)@coef
        ps0=ps[i]
        pp=np.clip(pp,ps0*.76,ps0*1.32)
        usew=w*strength
        result[i]=ps0*(1-usew)+pp*usew
    return result
