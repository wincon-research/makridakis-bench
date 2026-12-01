from functools import lru_cache
import numpy as np
from scipy.linalg import cholesky,cho_solve
from scipy.special import softmax

@lru_cache(maxsize=48)
def grid(n,h,m,kind=0):
    k=n+h
    t=np.arange(k,dtype='d'); d=np.abs(t[:,None]-t); i=np.eye(n)
    td=t/m
    RW=np.minimum(td[:,None],td)
    trend=np.outer(td,td)
    mm=np.minimum(td[:,None],td)
    mx=np.maximum(td[:,None],td)
    I2=mm**2*(mx-mm/3)/2
    identity=(d==0).astype(float)
    disc=(d%m==0).astype(float)
    smooth=np.cos(d*2*np.pi/m)+.35*np.cos(d*4*np.pi/m)+.15*np.cos(d*6*np.pi/m)
    seasonal=.65*disc+.35*smooth/1.5 if m>1 else np.zeros((k,k))
    if kind==1: seasonal=.92*disc+.08*smooth/1.5
    dynamic=[seasonal*np.exp(-d/(q*m)) for q in [1.8,5.]]
    Sorder=np.array([0.,.12,.50,2.2,11.,60.,370.]) if m>1 else np.array([0.])
    storage=[]
    priors=[]
    typ=[]
    def insert(C,prior,tp,levmag,ssmag):
        K=C[:n,:n]+i
        try:
            L=cholesky(K,lower=True,check_finite=False)
        except Exception:
            return
        R=cho_solve((L,True),i,check_finite=False)
        a=R.sum(1); b=a.sum()
        Rt=R-a[:,None]*a[None,:]/b
        lp=np.log(np.diag(L)).sum()+.5*np.log(b)
        W=C[n:,:n]@Rt+(a/b)[None,:]
        storage.append((Rt.astype('f'),W.astype('f'),lp))
        priors.append(prior);typ.append((tp,levmag,ssmag))
    levels=[(t[0]*identity,0.,0,0)]
    for l in [.14,.9,5.,30.,180.]:
        levels.append((RW*l, -.22*np.log1p(l)-.3,1,l))
    for s in [1.5,5.,18.,70.]:
      K0=np.exp(-d/s)
      for l in [.4,2.,12.,85.]:
        levels.append((l*K0,-.25*np.log1p(l)-1.30,2,l))
    for s in [5.,15.,38.]:
      K0=(1+d/s)*np.exp(-d/s)
      for l in [1.5,9.,65.]:
        levels.append((l*K0,-.26*np.log1p(l)-1.40,3,l))
    for l in [.4,2.4,15.]:
        levels.append((I2*l,-1.65-.28*np.log1p(l),4,l))
        levels.append((trend*l,-1.40-.30*np.log1p(l),5,l))
    for l in [.35,2.2,15.]:
        levels.append((RW*l+trend*.45*l,-1.55-.22*np.log1p(l),6,l))
    for (K0,lp,tp,l) in levels:
      for S in Sorder:
        ls=-.22*np.log1p(S)
        insert(K0+S*seasonal,lp+ls+(0 if S else .28),tp,l,S)
        if S>=.5 and tp in (0,1,3,5,6) and (l<=30) and S in (.50,2.2,11.,60.,370.):
          insert(K0+S*(.30*seasonal+.70*dynamic[1]),lp+ls-1.45,tp,l,-S)
          if S in (2.2,11.,60.) and tp in (0,1,5):
            insert(K0+S*(.15*seasonal+.85*dynamic[0]),lp+ls-2.3,tp,l,-S)
    return np.stack([r[0] for r in storage]), np.stack([r[1] for r in storage]), np.array([r[2] for r in storage]), np.array(priors),np.array(typ)

def fitgrid(X,h,m,PR=None,opts=None):
    # X has shape (series, time) and positive-only values.
    if opts is None: opts={}
    X=np.asarray(X,'d')
    b,n=X.shape
    scales=np.maximum(np.median(X,axis=1),1e-10)
    x=X/scales[:,None]
    lx=np.log(np.maximum(x,1e-12))
    Rt,W,lp,prior,ty=grid(n,h,m,opts.get('kind',0))
    dt=Rt.diagonal(axis1=1,axis2=2)
    Ts=opts.get('trans',[0.,.5,1.])
    temp=opts.get('temp',1.6)
    strength=opts.get('prior_strength',.45)
    trim=opts.get('rob',2.7)
    dps=[]; lps=[]
    for tr in Ts:
        z=lx if tr==0 else np.expm1(lx*tr)/tr
        if PR is not None:
            sd=np.std(z[:,-min(3*m,n):],axis=1)
            phase=(np.arange(n+h)-n)%m
            shape=PR[:,phase]*sd[:,None]*strength
        else: shape=np.zeros((b,n+h))
        z=(z-shape[:,:n]).astype('f')
        jac=(tr-1)*lx.sum(1)
        pval=prior.copy()
        pval+=opts.get('seas_bias',0)*np.log1p(np.abs(ty[:,2]))+.12*opts.get('trend_bias',0)*np.log1p(ty[:,1])
        pval+=opts.get('dyn_bias',0)*(ty[:,2]<0)
        def score(z):
            yhat=Rt@z.T
            q=np.maximum(np.einsum('knb,bn->kb',yhat,z),1e-12)
            q0=np.maximum(q/(n-1),1e-13)
            ll=-lp[:,None]-.5*(n-1)*np.log(q0)+jac[None,:]
            return yhat,ll,q0
        rh,ll,q0=score(z)
        sp=ll+pval[:,None]
        wt=softmax(sp/temp,axis=0)
        evidence=np.max(sp,axis=0)+temp*np.log(np.exp((sp-np.max(sp,axis=0))/temp).sum(0))
        if trim:
            j=np.argmax(sp,axis=0)
            rr=(rh[j,:,np.arange(b)]/dt[j]); s0=np.sqrt(q0[j,np.arange(b),None]/dt[j])
            clip=np.clip(rr,-trim*s0,trim*s0); dd=rr-clip
            if opts.get('rob_mode',0)==1:
                dd*=.7
            z=z-dd
            if np.any(dd):
                rh,ll,q0=score(z)
                wt=softmax((ll+pval[:,None])/temp,axis=0)
        wpred=W@z.T
        p=np.einsum('kb,khb->bh',wt,wpred)+shape[:,n:]
        if tr==0: pf=np.exp(np.clip(p,-14,14))
        else: pf=np.maximum(1+tr*p,1e-5)**(1/tr)
        pf=np.clip(pf,np.min(x,axis=1,keepdims=True)*.35,np.max(x,axis=1,keepdims=True)*2.8)
        # Mild transform preference for raw when series use linearly stable seasonality.
        preference=opts.get('raw_bias',1.0)*tr
        dps.append(np.log(pf)); lps.append(evidence+preference)
    w=softmax(np.stack(lps)/(opts.get('transform_temp',3.0)),axis=0)
    return np.exp(np.einsum('kb,kbh->bh',w,np.array(dps)))*scales[:,None]

def predict_panel(hist,hs,ms,priors,opts=None):
    from collections import defaultdict
    groups=defaultdict(list)
    p=[None for _ in hist]
    for i,x in enumerate(hist):
        if len(x)<9 or np.min(x)<=0:
            p[i]=np.repeat(np.median(x[-max(1,ms[i]):]),hs[i])
        else: groups[len(x),hs[i],ms[i]].append(i)
    for (n,h,m),js in sorted(groups.items()):
        fp=fitgrid(np.stack([hist[j] for j in js]),h,m,None if priors is None else np.stack([priors[j] for j in js]),opts)
        for j,yp in zip(js,fp): p[j]=yp
    return p
