import numpy as np, warnings
warnings.filterwarnings('ignore')
def seas_idx(y,m):
    n=len(y)
    if m<=1 or n<3*m: return np.ones(m if m>1 else 1)
    # acf seasonality test
    yc=y-y.mean(); d=(yc**2).sum()
    ac=[(yc[k:]*yc[:-k]).sum()/d for k in range(1,m+1)]
    lim=1.645*np.sqrt((1+2*np.sum(np.square(ac[:-1])))/n)
    if abs(ac[m-1])<=lim: return np.ones(m)
    # classical multiplicative decomposition
    if m%2==0:
        w=np.r_[0.5,np.ones(m-1),0.5]/m
    else: w=np.ones(m)/m
    tr=np.convolve(y,w,mode='valid'); off=(len(w)-1)//2
    r=y[off:off+len(tr)]/tr
    idx=np.array([np.mean(r[(np.arange(len(r))+off)%m==k]) for k in range(m)])
    idx=idx/idx.mean()
    return idx
def ses(y,alpha):
    l=y[0]
    for v in y[1:]: l=alpha*v+(1-alpha)*l
    return l
def ses_fit(y):
    best=None
    for a in np.linspace(0.05,1,20):
        l=y[0];e=0
        for v in y[1:]:
            e+=(v-l)**2; l=a*v+(1-a)*l
        if best is None or e<best[0]: best=(e,a,l)
    return best[1],best[2]
def theta_fc(y,h):
    n=len(y); a,l=ses_fit(y)
    t=np.arange(n); b=np.polyfit(t,y,1)[0]
    return l+0.5*b*(np.arange(1,h+1)-1+1/a-((1-a)**n)/a) if a>0 else l+0*np.arange(h)
def deseason(y,m):
    idx=seas_idx(y,m); n=len(y)
    s=idx[np.arange(n)%m] if len(idx)>1 else np.ones(n)
    return y/s, idx
def reseason(f,idx,n,m):
    if len(idx)<=1: return f
    return f*idx[(n+np.arange(len(f)))%m]
def m_theta(y,h,m):
    pos=y.min()>0
    if pos:
        d,idx=deseason(y,m); f=theta_fc(d,h); return reseason(f,idx,len(y),m)
    return theta_fc(y,h)
def m_naive(y,h,m): return np.repeat(y[-1],h)
def m_snaive(y,h,m):
    if m>1 and len(y)>=m: return np.array([y[-m+(i%m)] for i in range(h)])
    return m_naive(y,h,m)
def m_ses(y,h,m):
    d,idx=deseason(y,m) if y.min()>0 else (y,np.ones(1)); a,l=ses_fit(d); return reseason(np.repeat(l,h),idx,len(y),m)
def m_damped(y,h,m,phi=0.9):
    d,idx=deseason(y,m) if y.min()>0 else (y,np.ones(1))
    # holt damped with grid search
    best=None
    for a in [0.1,0.3,0.5,0.8,1.0]:
      for b in [0.01,0.05,0.1,0.2]:
        l=d[0];t=d[1]-d[0] if len(d)>1 else 0;e=0
        for v in d[1:]:
            p=l+phi*t; e+=(v-p)**2
            ln=a*v+(1-a)*p; t=b*(ln-l)+(1-b)*phi*t; l=ln
        if best is None or e<best[0]: best=(e,l,t)
    _,l,t=best
    f=l+np.cumsum(phi**np.arange(1,h+1))*t
    return reseason(f,idx,len(y),m)
def m_ets(y,h,m):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    try:
        d,idx=deseason(y,m) if y.min()>0 else (y,np.ones(1))
        r=ExponentialSmoothing(d,trend='add',damped_trend=True,initialization_method='estimated').fit()
        return reseason(r.forecast(h),idx,len(y),m)
    except Exception: return m_theta(y,h,m)
