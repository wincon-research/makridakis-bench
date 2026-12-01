import numpy as np, json, warnings, os
warnings.filterwarnings('ignore')

from multiprocessing import Pool
from models import seas_test, decompose

def load(path):
    return [json.loads(l) for l in open(path)]

def _run(args):
    y,h,m,methods=args
    from statsforecast.models import (SimpleExponentialSmoothingOptimized, Holt, AutoETS,
        Theta, OptimizedTheta, DynamicOptimizedTheta, AutoARIMA, AutoCES, Naive)
    y=np.asarray(y,float)
    out={}
    seasonal = seas_test(y,m)
    if seasonal:
        si=decompose(y,m)
        n=len(y)
        sin=si[np.arange(n)%m]; sif=si[np.arange(n,n+h)%m]
        yd=y/sin
    else:
        sif=np.ones(h); yd=y
    def safe(fn, yy):
        try:
            f=np.asarray(fn(yy),float)
            if not np.all(np.isfinite(f)): raise ValueError
            return f
        except Exception:
            return np.full(h, yy[-1])
    for meth in methods:
        if meth=='naive2': f=np.full(h,yd[-1])*sif
        elif meth=='snaive':
            f=np.array([y[len(y)-m+(i%m)] for i in range(h)]) if (m>1 and len(y)>=m) else np.full(h,y[-1])
        elif meth=='ses': f=safe(lambda z: SimpleExponentialSmoothingOptimized().forecast(y=z,h=h)['mean'],yd)*sif
        elif meth=='holt': f=safe(lambda z: AutoETS(model='AAN',damped=False).forecast(y=z,h=h)['mean'],yd)*sif
        elif meth=='damped': f=safe(lambda z: AutoETS(model='AAN',damped=True).forecast(y=z,h=h)['mean'],yd)*sif
        elif meth=='theta': f=safe(lambda z: Theta(season_length=1).forecast(y=z,h=h)['mean'],yd)*sif
        elif meth=='otheta': f=safe(lambda z: OptimizedTheta(season_length=1).forecast(y=z,h=h)['mean'],yd)*sif
        elif meth=='dotm': f=safe(lambda z: DynamicOptimizedTheta(season_length=1).forecast(y=z,h=h)['mean'],yd)*sif
        elif meth=='autoets': f=safe(lambda z: AutoETS(season_length=m).forecast(y=z,h=h)['mean'],y)
        elif meth=='autoets_d': f=safe(lambda z: AutoETS(season_length=1).forecast(y=z,h=h)['mean'],yd)*sif
        elif meth=='arima': f=safe(lambda z: AutoARIMA(season_length=m).forecast(y=z,h=h)['mean'],y)
        elif meth=='ces': f=safe(lambda z: AutoCES(season_length=m).forecast(y=z,h=h)['mean'],y)
        else: raise ValueError(meth)
        out[meth]=f
    return out

def predict_all(recs, methods, procs=8, cut=0):
    args=[]
    for r in recs:
        y=r['y'][:len(r['y'])-cut] if cut else r['y']
        args.append((y,r['horizon'],r['season_length'],methods))
    with Pool(procs) as p:
        res=p.map(_run,args,chunksize=8)
    return {k:[d[k] for d in res] for k in methods}

def smape(y,p):
    y=np.asarray(y);p=np.asarray(p)
    d=np.abs(y)+np.abs(p)
    v=np.where(d==0,0,200*np.abs(y-p)/np.where(d==0,1,d))
    return v.mean()
