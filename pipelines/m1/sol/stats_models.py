import numpy as np, warnings
warnings.filterwarnings('ignore')
from forecast import baseline
NAMES=['baseline','naive','snaive','mean','median','drift','theta','otm','dotm','ets','ets_damped','ets_noseason','ces','logtheta','logets','theta_ns','lin3','lin6','lin12','lin24']
def stat_preds(y,h,m):
 from statsforecast.models import Theta,OptimizedTheta,DynamicOptimizedTheta,AutoETS,AutoCES
 y=np.asarray(y,dtype=float);n=len(y);out=[]
 out.append(baseline(y,h,m));out.append(np.repeat(y[-1],h));out.append(np.resize(y[-m:],h));out.append(np.repeat(np.mean(y[-max(m,3):]),h));out.append(np.repeat(np.median(y[-max(m,3):]),h));out.append(y[-1]+np.arange(1,h+1)*(y[-1]-y[0])/max(1,n-1))
 for name in NAMES[6:16]:
  try:
   if name=='theta':model=Theta(season_length=m)
   elif name=='otm':model=OptimizedTheta(season_length=m)
   elif name=='dotm':model=DynamicOptimizedTheta(season_length=m)
   elif name=='ets':model=AutoETS(season_length=m)
   elif name=='ets_damped':model=AutoETS(season_length=m,damped=True)
   elif name=='ets_noseason':model=AutoETS(season_length=1)
   elif name=='ces':model=AutoCES(season_length=m)
   elif name=='logtheta':model=Theta(season_length=m)
   elif name=='logets':model=AutoETS(season_length=m)
   elif name=='theta_ns':model=Theta(season_length=1)
   z=np.log(np.maximum(y,1e-8)) if name.startswith('log') else y
   p=model.forecast(y=z,h=h)['mean']
   if name.startswith('log'):p=np.exp(np.clip(p,-20,30))
  except Exception:p=out[0].copy()
  out.append(p)
 for k in [3,6,12,24]:
  # seasonal adjustment using detrended ratios
  if m>1 and n>=2*m:
   from statsmodels.tsa.seasonal import seasonal_decompose
   try:
    ss=seasonal_decompose(y,model='multiplicative',period=m).seasonal;z=y/ss;sf=ss[(n+np.arange(h))%m]
   except Exception:z=y;sf=np.ones(h)
  else:z=y;sf=np.ones(h)
  k=min(k,n);sl,ic=np.polyfit(np.arange(k),z[-k:],1);pred=(ic+sl*(k-1+np.cumsum(.95**np.arange(1,h+1))))*sf;out.append(pred)
 out=np.array(out).T;out=np.nan_to_num(out,nan=y[-1],posinf=y[-1],neginf=y[-1]);return np.clip(out,np.mean(y)*.001,np.max(y)*20)
