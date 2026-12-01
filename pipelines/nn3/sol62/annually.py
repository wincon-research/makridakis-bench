from collections import defaultdict
import numpy as np
from scipy.linalg import solve
from statfast import safe_ac

def stable_center(x,w=None,rob=2.4):
    if w is None:w=np.ones(x.shape[0])
    s=w.sum()
    v=np.einsum('i,ij->j',w,x)/s
    if not rob:return v
    for _ in range(2):
        r=x-v
        sg=np.sqrt(np.einsum('i,ij->j',w,r*r)/s)
        med=np.median(abs(r),axis=0)*1.4826
        scl=np.maximum(.6*sg,np.maximum(.65*med,np.median(sg)*.21))
        rr=np.maximum(1,np.abs(r)/np.maximum(scl*rob,1e-6))
        we=w[:,None]/rr
        v=np.sum(we*x,axis=0)/we.sum(0)
    return v

def season_one(z,h,m,s,c):
    # s observations into the latest annual block.
    n=len(z); hist=z[:-s] if s else z
    k=min(len(hist)//m,c.get('maxyears',20))
    if k<2:return None,0
    hist=hist[-m*k:].reshape(k,m)
    we=np.exp(-(k-1-np.arange(k))/c.get('window',4.))
    avg=stable_center(hist,we,c.get('rob',2.4))
    # Analyze yearly trajectories with regularization on the conditional covariance.
    Yr=hist-avg
    sy=Yr.mean(1)
    cen=Yr-sy[:,None]
    if c.get('rob',2.4):
      sig=np.maximum(.6*np.std(cen,axis=0),np.median(np.abs(cen),axis=0)*1.4826)
      sig=np.maximum(sig,np.median(sig)*.35)+1e-8
      cen=np.clip(cen,-c['rob']*sig,c['rob']*sig) if 'rob' in c else np.clip(cen,-2.4*sig,2.4*sig)
    v=np.sum(we[:,None]*cen**2,axis=0)/max(we.sum()-.7,1)
    v0=max(v.mean(),1e-8)
    cal=np.mean(sy**2) / max(v0,1e-8)
    # Discount shape estimation where repeatability is weak.
    sh=np.mean((avg-avg.mean())**2)
    st=np.clip((sh-v0*.85/k)/(sh+v0*.22/k),.0,1.)
    sf0=c.get('shrink',.55)
    mu=avg.mean()+(avg-avg.mean())*(1-sf0*(1-st))
    dyn=c.get('dyn',.5)
    amp=avg-avg.mean()
    denom=np.sum(amp**2)
    if denom>1e-9:
        B=(cen@amp)/denom
        bc=np.clip(safe_ac(B,1),0,.75)*dyn
        bf=bc*B[-1]
        amp_c=np.clip((cen@amp)/max(denom,1e-6),-1.5,1.5)
    else: bf=0; amp_c=np.zeros(k)
    # Fit a regularized annual level extrapolation. Update current year from observed data below.
    levs=hist.mean(1)
    a=np.arange(k,dtype=float)
    t0=np.sum(a*we)/we.sum()
    var=np.sum(we*(a-t0)**2)
    slope=np.dot(we*(a-t0),levs)/max(var,.01)
    r0=levs-np.average(levs,weights=we)-slope*(a-t0)
    ssc=np.mean(r0**2)
    ss=np.std(levs)
    ltrend=np.clip(slope*slope/(slope*slope+1.1*(ssc+v0/m)/max(k,2)),0,1)
    confirm=1.-min(1.,np.std(np.diff(levs))/max(ss*1.5,1e-9))
    b=np.clip((cal-.04)/(cal+.18),0,1)
    local=c.get('local',.65)*b
    slope*=c.get('trend',.6)*(.2+.8*ltrend)*(.68+.32*confirm)
    es=avg.mean()
    e0=es+local*(levs[-1]-es)
    if k>=3: e0+=.16*local*(levs[-2]-es)
    f0=e0+.62*slope
    # Covariances among same-year residuals; dense empirical deviations are shrunk.
    R=cen
    cov=(R.T*we)@R/max(we.sum()-.65,1)
    T=np.arange(m)
    H=np.minimum(np.abs(T[:,None]-T),m-np.abs(T[:,None]-T))
    sig2=c.get('offdiag',.55)
    K=(1-.65*sig2)*np.diag(.63*v+.37*v0)+sig2*cov+.21*np.exp(-H/2.8)*np.sqrt((.65*v+.35*v0)[:,None]*(.65*v+.35*v0)[None,:])
    dvd=np.mean(np.diff(levs)**2)*.75 if k>=3 else np.var(levs)
    K+=min(dvd+v0*.035,np.var(levs)+.6*v0)
    P=mu-mu.mean()+f0+bf*amp
    corr=np.zeros(m)
    if s:
        dx=z[-s:]-P[:s]
        C=K[:s,:s]
        rob=c.get('clip',3.0)
        dx=np.clip(dx,-rob*np.sqrt(np.diag(C)),rob*np.sqrt(np.diag(C)))
        w=solve(C,dx,assume_a='pos',check_finite=False)
        corr=K[:,:s]@w
        # Exclude nominal direct reconstruction when extracting the level correction.
        lev_c=(min(dvd+v0*.035,np.var(levs)+.6*v0))*np.sum(w)
    else:lev_c=0
    q=np.empty(h)
    for j in range(h):
        d,mj=divmod(j+s,m)
        if d==0:
            q[j]=P[mj]+corr[mj]
        else:
            grow=min(d,3)*.68
            q[j]=P[mj]+grow*slope+(c.get('keep',.65)**d)*(lev_c+.18*corr[mj])
    reliability=np.clip(st,.05,1.)
    return q,reliability

def annual_predict(x,h,m,c):
    if m<2 or len(x)<m*2 or np.any(x<=0):return np.repeat(np.median(x[-m:]),h)
    sc=np.median(x); X=x/sc
    tr=c.get('tr',.5)
    Z=np.log(X) if tr==0 else np.expm1(tr*np.log(X))/tr
    cfgs=c.get('stride',3)
    pp=[];ww=[]
    for j in range(0,m,cfgs):
        q,r=season_one(Z,h,m,j,c)
        if q is None: continue
        # Give some preference to the freshest full trajectory near the cutoff.
        pp.append(q);ww.append((.6+.4*r)*(1-.25*j/m))
    if not pp:return np.repeat(np.median(x[-m:]),h)
    P=np.average(pp,axis=0,weights=ww)
    if tr==0:p=np.exp(np.clip(P,-14,14))
    else:p=np.maximum(1+tr*P,1e-5)**(1/tr)
    return np.clip(p,np.min(X)*.40,np.max(X)*2.85)*sc
