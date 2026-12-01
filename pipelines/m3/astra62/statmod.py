import warnings
import numpy as np
from common import *
from base import base
from statsforecast.models import AutoTheta, OptimizedTheta, DynamicOptimizedTheta, Theta, AutoETS, AutoCES, AutoARIMA
def stat_pred(t):
    r,names=t; y=r['y'];m=r['season_length'];h=r['horizon']
    p=base(y,m,h); fits=[]
    for name in names:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                if name=='base':z=p
                elif name=='last':z=np.repeat(y[-1],h)
                else:
                    model={'auto':lambda:AutoTheta(m),'theta':lambda:Theta(m),'dot':lambda:DynamicOptimizedTheta(m),'ot':lambda:OptimizedTheta(m),'ets':lambda:AutoETS(m),'damped':lambda:AutoETS(m,model='ZAZ',damped=True),'ces':lambda:AutoCES(m),'arima':lambda:AutoARIMA(season_length=m,max_p=3,max_q=3,max_P=1,max_Q=1,nmodels=30,approximation=True),'logets':lambda:AutoETS(m,model='ZZA')}[name]()
                    z=model.forecast(y=np.log(y) if name=='logets' else y,h=h)['mean']
                    if name=='logets':z=np.exp(z)
                if not np.isfinite(z).all():z=p
        except Exception:z=p
        fits.append(np.clip(z,max(.1*np.min(y),0.) if np.min(y)>=0 else -np.inf,4*np.max(y) if np.max(y)>0 else np.inf))
    return np.array(fits)
def predict(rs,names,threads=4):
    from multiprocessing import get_context
    with get_context('fork').Pool(threads) as pool:res=list(pool.imap(stat_pred,((r,names) for r in rs),chunksize=4))
    return {n:pad([v[i] for v in res]) for i,n in enumerate(names)}
if __name__=='__main__':
    import sys,time
    rs=load();fold=int(sys.argv[1]);names=sys.argv[3:]
    t=time.time()
    for n,p in predict(split(rs,fold),names,int(sys.argv[2])).items():
        print(n, scores(rs,p,fold) if fold else None,round(time.time()-t,2),flush=True);np.save(f'dev/{n}_{fold}.npy',p)
