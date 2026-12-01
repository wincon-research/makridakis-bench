import numpy as np, warnings
warnings.filterwarnings('ignore')
from statsforecast.models import AutoETS,Theta,OptimizedTheta,DynamicOptimizedTheta,AutoCES
from baseline import baseline
NAMES=['naive','snaive','baseline','theta','otm','dotm','ets','damped','ces','logtheta','logets']
def predict(y,h,m):
 y=np.asarray(y,dtype=float);y=np.nan_to_num(y); out=[]
 out=[np.repeat(y[-1],h),np.resize(y[-m:],h),baseline(y,h,m)]
 for name in NAMES[3:]:
  try:
   z=y.copy(); pos=np.min(y)>0
   if name.startswith('log'):
    if not pos: z=np.maximum(z,.01)
    z=np.log(z)
   if name in ['theta','logtheta']: model=Theta(season_length=m,decomposition_type='multiplicative' if name=='theta' and pos else 'additive')
   elif name=='otm': model=OptimizedTheta(season_length=m,decomposition_type='multiplicative' if pos else 'additive')
   elif name=='dotm': model=DynamicOptimizedTheta(season_length=m,decomposition_type='multiplicative' if pos else 'additive')
   elif name=='ces':model=AutoCES(season_length=m)
   elif name=='damped':model=AutoETS(season_length=m,model='ZZZ',damped=True)
   else:model=AutoETS(season_length=m,model='ZZZ')
   p=model.forecast(z,h)['mean']
   if name.startswith('log'):p=np.exp(np.clip(p,-20,25))
   if not np.all(np.isfinite(p)):p=out[2]
   p=np.clip(p, min(0,np.min(y)*3), max(np.max(y)*10,1))
  except Exception:p=out[2]
  out.append(p)
 return np.asarray(out)
