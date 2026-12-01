import numpy as np,hashlib
from statsforecast.models import AutoETS,AutoARIMA

def fingerprint(y,m=12):return hashlib.sha256(np.asarray(y,dtype='<f8').tobytes()+str(m).encode()).hexdigest()
def fit_models(y,m=12):
 y=np.asarray(y,float);scale=max(np.mean(np.abs(y)),1e-8);z=y/scale;models={}
 for name,window,model in [('ets',None,AutoETS(season_length=m)),('ets60',60,AutoETS(season_length=m)),('ets36',36,AutoETS(season_length=m)),('ets60d',60,AutoETS(season_length=m,damped=True)),('ets60m',60,AutoETS(season_length=m,model='ZZM',damped=True)),('arima',None,AutoARIMA(season_length=m,max_p=3,max_q=3,max_P=1,max_Q=1,nmodels=40))]:
  try:models[name]=model.fit(y=z[-window:] if window else z)
  except:models[name]=None
 return {'scale':scale,'models':models,'fallback':float(np.mean(y[-m:]))}
def predict_models(fit,h):
 p={}
 for name,model in fit['models'].items():
  try:p[name]=np.maximum(model.predict(h=h)['mean'],.0001)*fit['scale']
  except:p[name]=np.repeat(fit['fallback'],h)
 return p

def ridge_forecast(y,h,m=12):
 y=np.asarray(y,float);sc=np.mean(y);z=y/sc;n=len(y);out=[]
 for trans in ['raw','log']:
  v=z if trans=='raw' else np.log(np.maximum(z,1e-4));w=min(60,n);t=np.arange(n-w,n);tf=np.arange(n,n+h)
  X=np.column_stack([np.ones(w),(t-n+.5)/12]+[(t%m==j).astype(float) for j in range(m)])
  XX=np.column_stack([np.ones(h),(tf-n+.5)/12]+[(tf%m==j).astype(float) for j in range(m)])
  coef=np.linalg.solve(X.T@X+np.diag([.0001,1.]+[1.]*m),X.T@v[-w:]);coef[1]=0;p=XX@coef
  if trans=='log':p=np.exp(np.clip(p,-10,5))
  out.append(np.maximum(p,.0001)*sc)
 return np.mean(out,0)
