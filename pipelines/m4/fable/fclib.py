import json, numpy as np

CAP = {'YEARLY':80,'QUARTERLY':200,'MONTHLY':480,'WEEKLY':520,'DAILY':500,'HOURLY':960}

def load(path):
    recs=[]
    with open(path) as f:
        for line in f:
            recs.append(json.loads(line))
    return recs

def pad(ys, cap):
    n=len(ys); T=min(cap, max(len(y) for y in ys))
    X=np.full((n,T),np.nan); 
    for i,y in enumerate(ys):
        y=np.asarray(y,float)[-T:]; X[i,T-len(y):]=y
    return X

def acf(X, lags):
    # X: n x T with nan left pads; returns n x lags acf (lag 1..lags)
    m=~np.isnan(X); n=m.sum(1)
    Xz=np.where(m,X,0.0); mu=Xz.sum(1)/n
    D=np.where(m,X-mu[:,None],0.0); var=(D**2).sum(1)
    out=np.zeros((X.shape[0],lags))
    for k in range(1,lags+1):
        out[:,k-1]=(D[:,k:]*D[:,:-k]).sum(1)/np.maximum(var,1e-12)
    return out

def seas_indices(X, m):
    """classical multiplicative decomposition seasonal indices; X n x T (nan padded). returns n x m indices aligned so that index j corresponds to position (T-1-j) mod m backwards... we return idx for time t = (t mod m) with t counted from the end: s[(T-1 - t) % m]"""
    n,T=X.shape
    # centered moving average
    if m%2==0:
        w=np.r_[0.5,np.ones(m-1),0.5]/m
    else:
        w=np.ones(m)/m
    k=len(w)//2
    Xf=np.where(np.isnan(X),0.0,X)
    M=np.full((n,T),np.nan)
    # convolution along axis 1 for valid positions
    for i in range(n):
        pass
    # vectorized: use sliding window sum
    from numpy.lib.stride_tricks import sliding_window_view as swv
    Wv=swv(Xf,len(w),axis=1)  # n x (T-len+1) x len
    ma=(Wv*w).sum(2)
    M[:,k:T-k]=ma
    # invalidate positions where window includes nan
    nanc=np.isnan(X).astype(float)
    nanw=swv(nanc,len(w),axis=1).sum(2)
    M[:,k:T-k][nanw>0]=np.nan
    R=X/M
    # positions relative to end: pos = (T-1-t) % m
    t=np.arange(T); pos=(T-1-t)%m
    S=np.ones((n,m))
    for j in range(m):
        cols=R[:,pos==j]
        cnt=(~np.isnan(cols)).sum(1); s=np.nansum(cols,1)
        S[:,j]=np.where(cnt>0, s/np.maximum(cnt,1), 1.0)
    S=S/S.mean(1,keepdims=True)
    return S  # S[:,j] applies to times with (T-1-t)%m==j; future step h (1-based) -> j=(-h)%m

def seasonal_test(X, m):
    if m<=1: return np.zeros(X.shape[0],bool)
    n=(~np.isnan(X)).sum(1)
    A=acf(X,m)
    lim=1.645*np.sqrt((1+2*(A[:,:m-1]**2).sum(1))/n)
    return (np.abs(A[:,m-1])>lim) & (n>=3*m)

def deseason(X, m, H):
    """returns deseasonalized X and seasonal multipliers for future H steps (n x H) and in-sample (n x T)"""
    n,T=X.shape
    seas=seasonal_test(X,m) if m>1 else np.zeros(n,bool)
    Sin=np.ones((n,T)); Sout=np.ones((n,H))
    if seas.any():
        S=seas_indices(X[seas],m)
        t=np.arange(T); pos=(T-1-t)%m
        Sin[seas]=S[:,pos]
        h=np.arange(1,H+1); posh=(-h)%m
        Sout[seas]=S[:,posh]
    return X/Sin, Sin, Sout

def ses_fit(X, alphas):
    """vectorized SES over alpha grid. returns best alpha (n,), final level (n,), sse"""
    n,T=X.shape; m=~np.isnan(X)
    best=np.full(n,np.inf); ba=np.zeros(n); bl=np.zeros(n)
    first=np.argmax(m,1); x0=X[np.arange(n),first]
    for a in alphas:
        l=x0.copy(); sse=np.zeros(n)
        for t in range(T):
            xt=X[:,t]; mt=m[:,t]
            e=np.where(mt, xt-l, 0.0)
            # skip first obs error
            sse+=np.where(mt & (t>first), e**2, 0.0)
            l=np.where(mt, l+a*e, l)
        upd=sse<best; best=np.where(upd,sse,best); ba=np.where(upd,a,ba); bl=np.where(upd,l,bl)
    return ba, bl, best

def linreg_slope(X):
    n,T=X.shape; m=~np.isnan(X); cnt=m.sum(1)
    t=np.arange(T,dtype=float)[None,:]
    tm=np.where(m,t,0).sum(1)/cnt; xm=np.where(m,X,0).sum(1)/cnt
    dt=np.where(m,t-tm[:,None],0); dx=np.where(m,X-xm[:,None],0)
    b=(dt*dx).sum(1)/np.maximum((dt**2).sum(1),1e-12)
    return b, xm, tm

def theta(X, H, alphas=np.linspace(0.05,1.0,20)):
    n,T=X.shape; cnt=(~np.isnan(X)).sum(1)
    a,l,_=ses_fit(X,alphas)
    b,_,_=linreg_slope(X)
    h=np.arange(1,H+1)[None,:]
    F=l[:,None]+0.5*b[:,None]*(h-1+1/a[:,None]-((1-a[:,None])**cnt[:,None])/a[:,None])
    return F

def naive(X,H):
    return np.repeat(X[:,-1:],H,1)

def holt_fit(X, H, damped=True, alphas=np.linspace(0.1,1.0,10), betas=np.linspace(0.05,0.5,6), phis=(0.8,0.9,0.95,0.98)):
    n,T=X.shape; m=~np.isnan(X); first=np.argmax(m,1)
    idx=np.arange(n)
    x0=X[idx,first]; x1=X[idx,np.minimum(first+1,T-1)]
    best=np.full(n,np.inf); BF=np.zeros((n,H))
    hs=np.arange(1,H+1)
    for phi in (phis if damped else (1.0,)):
        for a in alphas:
            for be in betas:
                l=x0.copy(); bb=x1-x0; sse=np.zeros(n)
                for t in range(T):
                    xt=X[:,t]; mt=m[:,t]&(t>first)
                    f=l+phi*bb; e=np.where(mt,xt-f,0.0); sse+=e**2
                    ln=l+phi*bb+a*e; bn=phi*bb+a*be*e
                    l=np.where(mt,ln,l); bb=np.where(mt,bn,bb)
                upd=sse<best; best=np.where(upd,sse,best)
                if phi<1: cum=np.cumsum(phi**hs)
                else: cum=hs.astype(float)
                F=l[:,None]+bb[:,None]*cum[None,:]
                BF=np.where(upd[:,None],F,BF)
    return BF
