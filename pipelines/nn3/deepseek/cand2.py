import numpy as np, warnings, logging
warnings.filterwarnings("ignore")
logging.getLogger('statsmodels').setLevel(logging.ERROR)

def _idx(n,m,h): return [n-m+(i%m) for i in range(h)]

def snaive(y,h,m):
    n=len(y)
    if n<m: return np.full(h,y[-1])
    return np.array([y[n-m+(i%m)] for i in range(h)])

def season_mean(y,h,m,k=2,decay=1.0):
    n=len(y)
    kk=min(k, n//m)
    if kk<1: return np.full(h,y[-1])
    idx=_idx(n,m,h)
    out=[]
    for i in idx:
        vals=[]; w=[]
        for j in range(kk):
            if i-j*m>=0:
                vals.append(y[i-j*m]); w.append(decay**j)
        vals=np.array(vals); w=np.array(w)
        out.append(float((vals*w).sum()/w.sum()))
    return np.array(out)

def mean2(y,h,m): return season_mean(y,h,m,2)
def mean3(y,h,m): return season_mean(y,h,m,3)
def mean4(y,h,m): return season_mean(y,h,m,4)
def mean3d(y,h,m): return season_mean(y,h,m,3,0.7)
def mean2d(y,h,m): return season_mean(y,h,m,2,0.6)

def shrink_mean(y,h,m,alpha=0.5):
    # shrink seasonal pattern toward overall mean
    n=len(y)
    sm=season_mean(y,h,m,3)
    gm=np.mean(y[-min(n,3*m):])
    return alpha*sm+(1-alpha)*gm

def ses_deseason(y,h,m,alpha=0.3):
    n=len(y)
    if n<2*m: return season_mean(y,h,m,1)
    k=n//m
    si=np.array([np.mean(y[j::m][:k]) for j in range(m)])
    gm=np.mean(y)
    if gm<=0: return season_mean(y,h,m,2)
    si=si/gm
    des=y/np.tile(si,k+1)[:n]
    lvl=des[0]
    for v in des[1:]:
        lvl=alpha*v+(1-alpha)*lvl
    sif=np.array([si[(n+i)%m] for i in range(h)])
    return np.maximum(lvl*sif,0)

def theta(y,h,m):
    from statsmodels.tsa.forecasting.theta import ThetaModel
    try:
        tm=ThetaModel(y,period=m,deseasonalize=True).fit()
        p=np.asarray(tm.forecast(h),float)
        if np.all(np.isfinite(p)): return np.maximum(p,0)
    except Exception:
        pass
    return season_mean(y,h,m,2)

def hw(y,h,m,seasonal='add',damped=True):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    try:
        mdl=ExponentialSmoothing(y,trend='add',seasonal=seasonal,seasonal_periods=m,
                                 damped_trend=damped, initialization_method='estimated')
        fit=mdl.fit(optimized=True)
        p=np.asarray(fit.forecast(h),float)
        if np.all(np.isfinite(p)) and p.min()>=0: return p
    except Exception:
        pass
    return season_mean(y,h,m,2)

def hw_a(y,h,m): return hw(y,h,m,'add',True)
def hw_m(y,h,m): return hw(y,h,m,'mul',True) if np.min(y)>0 else hw(y,h,m,'add',True)
