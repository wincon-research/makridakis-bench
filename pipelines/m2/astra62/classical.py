import warnings,numpy as np
def classic(z,s,h,kind):
 from statsforecast import models
 fam,trans=kind.split('_')
 if fam=='ets':mod=models.AutoETS(season_length=s)
 elif fam=='theta':mod=models.AutoTheta(season_length=s,decomposition_type='additive' if trans=='log' else 'multiplicative')
 elif fam=='ces':mod=models.AutoCES(season_length=s)
 elif fam=='arima':mod=models.AutoARIMA(season_length=s,max_p=3,max_q=3,max_P=1,max_Q=1,nmodels=35)
 else:raise ValueError
 a=z.copy()/np.mean(z)
 if trans=='log':a=np.log(a)+10
 try:
  with warnings.catch_warnings():
   warnings.simplefilter("ignore");p=mod.forecast(y=a,h=h)['mean']
  if trans=='log':p=np.exp(np.minimum(10,p-10))
  p=p*np.mean(z)
  if not np.all(np.isfinite(p)) or np.any(p<=np.min(z)*.1) or np.any(p>=np.max(z)*5):raise ValueError
  return p
 except Exception:
  from base import baseline
  return baseline(z,s,h)
