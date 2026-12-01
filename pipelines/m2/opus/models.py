import numpy as np, warnings
warnings.filterwarnings('ignore')
from statsforecast.models import AutoETS, AutoTheta, AutoARIMA, Theta, OptimizedTheta, DynamicOptimizedTheta, SeasonalNaive, Naive, RandomWalkWithDrift, AutoCES
def _fit(model,y,h):
    try:
        f=model.forecast(y=np.asarray(y,float),h=h)['mean']
        if np.all(np.isfinite(f)): return np.asarray(f)
    except Exception as e: pass
    return None
def snaive(y,h,m):
    y=np.asarray(y,float)
    if len(y)<m: return np.repeat(y[-1],h)
    return np.array([y[len(y)-m+(i%m)] for i in range(h)])
def naive(y,h,m): return np.repeat(float(y[-1]),h)
def mean_last(y,h,m): return np.repeat(float(np.mean(y[-m:])),h)
def seas_mean_level(y,h,m):
    # last-year seasonal pattern scaled by recent level (multiplicative)
    y=np.asarray(y,float)
    if len(y)<2*m: return mean_last(y,h,m)
    k=len(y)//m
    yy=y[len(y)-k*m:].reshape(k,m)
    idx=(yy/yy.mean(1,keepdims=True))[-3:].mean(0)
    lvl=y[-m:].mean()
    return np.array([lvl*idx[(i)%m] for i in range(h)])
def logwrap(fn):
    def g(y,h,m):
        y=np.asarray(y,float)
        if y.min()<=0: return fn(y,h,m)
        f=fn(np.log(y),h,m)
        return None if f is None else np.exp(f)
    return g
def ets(y,h,m): return _fit(AutoETS(season_length=m if len(y)>=2*m+2 else 1),y,h)
def ets_damped(y,h,m): return _fit(AutoETS(season_length=m if len(y)>=2*m+2 else 1,damped=True),y,h)
def theta(y,h,m): return _fit(AutoTheta(season_length=m if len(y)>=2*m+2 else 1),y,h)
def arima(y,h,m): return _fit(AutoARIMA(season_length=m if len(y)>=2*m+2 else 1),y,h)
def ces(y,h,m): return _fit(AutoCES(season_length=m if len(y)>=2*m+2 else 1),y,h)
def drift(y,h,m): return _fit(RandomWalkWithDrift(),y,h)
BASE={'snaive':snaive,'naive':naive,'mean12':mean_last,'smlevel':seas_mean_level,'ets':ets,'etsd':ets_damped,'theta':theta,'arima':arima,'ces':ces,'drift':drift,
 'lets':logwrap(ets),'ltheta':logwrap(theta),'larima':logwrap(arima),'letsd':logwrap(ets_damped)}
def run(name,y,h,m):
    f=BASE[name](y,h,m)
    if f is None or not np.all(np.isfinite(f)): f=seas_mean_level(y,h,m)
    return np.asarray(f,float)
