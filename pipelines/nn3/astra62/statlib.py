import warnings
import numpy as np
from baseline import basic
def stat(y,h=18,m=12,name='ets'):
    from statsforecast.models import AutoETS,AutoTheta,AutoARIMA,AutoCES,Theta,DynamicOptimizedTheta
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        base=basic(y,h,m); n=len(y)
        if name=='basic': return base
        if name=='sn': return np.resize(y[-m:],h)
        if name=='mean': return np.repeat(np.mean(y[-m:]),h)
        if name.startswith('log'): name=name[3:]; log=True
        else: log=False
        scale=max(np.median(abs(y)),1e-6)
        s=y/scale
        if log: s=np.log(s.clip(.001))+8
        if name=='ets': mod=AutoETS(m)
        if name=='theta': mod=AutoTheta(m,decomposition_type='additive' if log else 'multiplicative')
        if name=='arima': mod=AutoARIMA(season_length=m,max_p=3,max_q=3,max_P=1,max_Q=1,nmodels=45)
        if name=='ces': mod=AutoCES(m)
        try:
            pr=mod.forecast(s,h=h)['mean']
            if log: pr=np.exp(pr-8)
            pr=np.clip(pr,np.min(y)/scale*.6,np.max(y)/scale*1.5)*scale
            return np.where(np.isfinite(pr),pr,base)
        except Exception: return base
