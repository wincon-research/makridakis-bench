import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.linalg import solve

def advanced(y,h,m,spec):
 y=np.asarray(y,float);n=len(y);scale=np.mean(y[-m:]);kind=spec[0]
 if kind=='hp':
  _,lam,damp,log,shrink=spec
  y=y[-min(n,8*m):];n=len(y);z=np.log(np.maximum(y/scale,1e-8)) if log else y/scale
  eye=sparse.eye(n,format='csc');D=sparse.diags([np.ones(n-2),-2*np.ones(n-2),np.ones(n-2)],[0,1,2],shape=(n-2,n));season=sparse.csc_matrix(np.eye(m)[np.arange(n)%m]);X=sparse.hstack([eye,season],format='csc')
  pen=sparse.block_diag([lam*(D.T@D)+sparse.eye(n)*1e-7,sparse.eye(m)*(shrink*n/m)],format='csc');wt=np.ones(n)
  for _ in range(3):
   W=sparse.diags(wt);b=spsolve(X.T@W@X+pen,X.T@(wt*z));err=z-X@b;mad=np.median(abs(err-np.median(err)))+1e-6;wt=np.minimum(1,2*mad/np.maximum(abs(err),1e-10))
  trend=b[:n];season=b[n:];slope=np.mean(np.diff(trend[-min(n,3):]));f=trend[-1]+slope*np.cumsum(damp**np.arange(1,h+1))+season[np.arange(n,n+h)%m]
  return np.exp(np.clip(f,-20,20))*scale if log else np.maximum(f,.001)*scale
 if kind=='ridge':
  _,alpha,diff,window,log=spec
  y=y[-min(n,int(window*m)):];n=len(y);z=np.log(np.maximum(y/scale,1e-8)) if log else y/scale
  p=min(m+1,max(2,n//4));lags=sorted(set([1,2,3,min(m,p),p]));p=max(lags)
  d=np.diff(z) if diff else z
  if len(d)<=p+3:return np.full(h,y[-1])
  X=np.array([[d[t-j] for j in lags]+[1] for t in range(p,len(d))]);Y=d[p:];wt=.99**np.arange(len(Y))[::-1];pen=np.eye(X.shape[1])*alpha;pen[-1,-1]=alpha*.05
  b=solve(X.T@(wt[:,None]*X)+pen,X.T@(wt*Y),assume_a='pos');a=list(d)
  for k in range(h):a.append(float(np.dot([a[-j] for j in lags]+[1],b)))
  f=z[-1]+np.cumsum(a[-h:]) if diff else np.array(a[-h:])
  return np.exp(np.clip(f,-20,20))*scale if log else np.maximum(f,.001)*scale
 if kind=='more':
  from statsforecast.models import AutoCES,MSTL,AutoETS,AutoARIMA,OptimizedTheta
  _,name,log,window=spec;y=y[-int(window*m):] if window else y;z=np.log(np.maximum(y/scale,1e-8)) if log else y/scale
  if name=='ces':model=AutoCES(season_length=m)
  elif name=='mstl':model=MSTL(season_length=m,trend_forecaster=AutoETS(model='AAN',damped=True),stl_kwargs={'robust':True})
  elif name=='mstlar':model=MSTL(season_length=m,trend_forecaster=AutoARIMA(seasonal=False,max_p=3,max_q=3),stl_kwargs={'robust':True})
  elif name=='ot':model=OptimizedTheta(season_length=m,decomposition_type='additive' if log else 'multiplicative')
  r=model.forecast(z,h=h)['mean'];return np.exp(np.clip(r,-20,20))*scale if log else np.maximum(r,.001)*scale
 raise ValueError(spec)

def specs():
 s=[]
 for lam in [10,100,1000]:
  for damp in [.8,.95,1]:
   for log in [True,False]:s.append(('hp',lam,damp,log,.5))
 for alpha in [.01,.1,1,10]:
  for diff in [True,False]:
   for log in [True,False]:s.append(('ridge',alpha,diff,6,log))
 for name in ['ces','mstl','mstlar','ot']:
  for log in [True,False]:
   for win in [0,4]:s.append(('more',name,log,win))
 return s
