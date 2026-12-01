import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.linalg import solve
from smooth import transf,invert,trendfit,local
from analog import wmed
def seasprof(y,h=18,m=12,power=.35,mode='s',trend=.35):
    z,sc,shift=transf(y,power);n=len(z);t=np.arange(n);u=np.arange(n,n+h);ix=t%m;ux=u%m
    g,pp,sig,sh=trendfit(z,m,2.5)
    a=z-pp[ix]
    # estimate noise and robustness separately within each month, rather than absorbing rare peaks into level
    resid=z-g
    prof=np.array([np.median(resid[ix==k]) if np.any(ix==k) else 0 for k in range(m)])
    o=resid-prof[ix];sm=np.array([np.median(abs(o[ix==k]))*1.4826 if np.any(ix==k) else sig for k in range(m)])
    sm=.5*sm+.5*max(.00001,sig)
    w=1/np.maximum(sm[ix]**1.2,1e-8);w/=w.mean()
    g1=uniform_filter1d((z-prof[ix])*w,min(n,m+1),mode='reflect')/np.maximum(.00001,uniform_filter1d(w,min(n,m+1),mode='reflect'))
    # estimate dynamic common level and damped slope from deseasoned observations, adverse rows downweighted
    lev=z-prof[ix]*sh
    src=local(z,h,m,'b')-pp[ux]
    wrec=w*2**((t-n+1)/9); val=wmed(lev,wrec)
    lv=.75*src+.25*val
    medv=np.median(np.abs(o-np.median(o)))+1e-6
    out=[]
    for j,k in enumerate(ux):
        ts=t[ix==k]
        if len(ts)<2:out.append(lv[j]+sh*prof[k]);continue
        wt=2**((ts-n+1)/(12*3.5))
        # future-month conditional empirical level under both stationary and moving-level hypotheses
        f0=z[ts];f1=z[ts]+(lv[j]-g1[ts])
        def mm(v):return .7*wmed(v,wt)+.3*np.sum(v*wt)/wt.sum()
        sa=np.clip(1-(max(sig*.54,sm[k])**2)/(max(.000001,np.var(prof))*max(1,n/m-1)),.0,1)
        ss=.65*sh+.35*sa
        fp=ss*(.65*mm(f1)+.35*mm(f0))+(1-ss)*lv[j]
        if 'd' in mode and len(ts)>=3:
            dd=np.diff(f1)/m # relative phase trend, after common level adjustment
            # short, moderate persistence in relative seasonal profile
            fp+=ss*.28*np.median(dd[-5:])*min(m*1.6,(n+j-ts[-1]+m))
        out.append(fp)
    return invert(np.array(out),sc,shift,power)
def four(y,h=18,m=12,power=.5):
    z,sc,shift=transf(y,power);n=len(y);t=np.arange(n);u=np.arange(n,n+h)
    g,pp,sig,sh=trendfit(z,m,2.);sig=max(1e-6,sig)
    base=local(z,h,m,'b');r=z-g;z0=r.mean();r=r-z0
    # Bayesian harmonic regression, allow slight drift in the length of a seasonal cycle.
    ks=np.arange(1,m//2+1)
    w=2.**((t-n+1)/(5*m));tr=np.c_[np.ones(n),t/n-.5]
    preds=[];ll=[]
    for per in m*(1+np.array([-.095,-.055,-.028,-.012,0,.012,.028,.055,.095])):
        X=lambda t:np.c_[np.cos(t[:,None]*ks*2*np.pi/per),np.sin(t[:,None]*ks*2*np.pi/per)]
        a=X(t);af=X(u);W=np.r_[1./np.sqrt(ks),1./np.sqrt(ks)]**.6*min(2.5,max(.18,np.std(pp)/sig))
        for it in range(2):
            ww=w if it==0 else w*(1/np.maximum(1,abs(rr)/sig/1.7))
            b=np.linalg.solve((a.T*ww)@a+np.diag(1/W**2),(a.T*ww)@r);rr=r-a@b
        loss=np.sum(w*np.minimum((rr/sig)**2,4*abs(rr/sig)))
        ll.append(-.27*loss-abs(per-m)/(.026*m));preds.append(af@b)
    wt=np.exp(np.array(ll)-max(ll));ss=wt@preds/wt.sum()
    return invert(base-pp[u%m]+.75*ss+.25*pp[u%m],sc,shift,power)
