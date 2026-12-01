import numpy as np,warnings
from statsforecast.models import AutoETS,AutoTheta,Theta,OptimizedTheta,DynamicOptimizedTheta,AutoCES
warnings.filterwarnings('ignore')
NAMES=['naive','snaive','mean','drift','theta','otm','dotm','ets','damped','ces','logtheta','logets','logdamped','baseline']
def stat_predict(y,h,m):
 from forecast import baseline
 y=np.asarray(y,float);scale=max(np.mean(np.abs(y)),1e-8);z=y/scale;n=len(y);p=[]
 p.append(np.repeat(z[-1],h));p.append(np.resize(z[-min(m,n):],h));p.append(np.repeat(np.mean(z[-min(n,max(m,3)):]),h))
 k=min(n,max(m*2,8));slope=np.polyfit(np.arange(k),z[-k:],1)[0];p.append(np.maximum(z[-1]+slope*np.arange(1,h+1)*.8,0))
 for typ in ['theta','otm','dotm','ets','damped','ces','logtheta','logets','logdamped']:
  log=typ.startswith('log');t=typ.replace('log','');v=np.log(np.maximum(z,1e-8)) if log else z
  try:
   if t=='theta':model=Theta(season_length=m,decomposition_type='additive' if log else 'multiplicative')
   elif t=='otm':model=OptimizedTheta(season_length=m)
   elif t=='dotm':model=DynamicOptimizedTheta(season_length=m)
   elif t=='ets':model=AutoETS(season_length=m,model='ZZZ' if not log else 'ZZA')
   elif t=='damped':model=AutoETS(season_length=m,model='AAN',damped=True)
   elif t=='ces':model=AutoCES(season_length=m)
   a=model.forecast(y=v,h=h)['mean'];a=np.exp(np.clip(a,-15,10)) if log else a
   if not np.all(np.isfinite(a)):a=p[0]
   p.append(a)
  except Exception:p.append(p[0])
 p.append(baseline(z,h,m))
 return np.clip(np.array(p).T,0,max(10,4*np.max(z)))*scale

def split(r,fold=1):
 n=len(r['y']);h=min(r['horizon'],max(1,n//3)) if n-r['horizon']<8 else r['horizon']
 end=n-(fold-1)*h;cut=end-h
 if cut<6:return None
 return cut,end
