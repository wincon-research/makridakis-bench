import numpy as np,warnings
from statsforecast.models import AutoARIMA,AutoETS,AutoTheta,DynamicOptimizedTheta,AutoCES,MSTL
warnings.filterwarnings('ignore')
def sf_predict(y,h,s):
 y=np.maximum(np.asarray(y,dtype=float),1e-8);out={}
 for log in [False,True]:
  scale=np.mean(y);z=np.log(y) if log else y/scale
  for model in ['arima','ets','theta','dot','ces','mstl']:
   try:
    if model=='arima':m=AutoARIMA(season_length=s,max_p=3,max_q=3,max_P=1,max_Q=1,nmodels=35)
    elif model=='ets':m=AutoETS(season_length=s)
    elif model=='theta':m=AutoTheta(season_length=s,decomposition_type='additive' if log else 'multiplicative')
    elif model=='dot':m=DynamicOptimizedTheta(season_length=s,decomposition_type='additive' if log else 'multiplicative')
    elif model=='ces':m=AutoCES(season_length=s)
    else:m=MSTL(season_length=s)
    p=m.forecast(y=z,h=h)['mean'];p=np.exp(p) if log else p*scale
    out[f'sf_{model}_{log}']=np.clip(p,y.min()*.1,y.max()*5)
   except Exception:out[f'sf_{model}_{log}']=np.repeat(np.mean(y[-s:]),h)
 return out
