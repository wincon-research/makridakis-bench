import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.linalg import solve
import warnings
warnings.filterwarnings('ignore')

def regression(y,h,m,window=4,trend=1,damp=.95,log=True,shrink=.5,robust=True):
 y=np.asarray(y,float); n=len(y);w=min(n,max(m+3,int(window*m))) if window else n
 scale=np.mean(y[-min(n,m):]);z=np.log(np.maximum(y,scale*1e-5)) if log else y/scale
 ix=np.arange(n-w,n); t=(ix-n+1)/m; future=np.cumsum(damp**np.arange(1,h+1))/m
 X=np.column_stack([np.ones(w),t,np.eye(m)[ix%m]])
 penalty=np.diag([1e-7,0.01]+[shrink*w/m]*m)
 wt=np.ones(w)
 for _ in range(4 if robust else 1):
  b=solve(X.T@(wt[:,None]*X)+penalty,X.T@(wt*z[-w:]),assume_a='pos')
  err=z[-w:]-X@b;mad=np.median(abs(err-np.median(err)))+1e-6;wt=np.minimum(1,1.5*mad/np.maximum(abs(err),1e-10))
 b[1]*=trend
 f=b[0]+b[1]*future+b[2:][np.arange(n,n+h)%m]
 return np.exp(np.clip(f,-30,30)) if log else np.maximum(f*scale,scale*.001)

def seasonal(y,h,m,years=3,trend=0,damp=.95,shrink=1):
 y=np.asarray(y,float); n=len(y);z=np.log(np.maximum(y,1e-7));w=min(n,years*m)
 # smooth trend-adjusted seasonal pattern
 ma=uniform_filter1d(z,size=m,mode='nearest');d=z-ma
 sf=np.array([np.median(d[max(0,n-w):][np.arange(max(0,n-w),n)%m==i]) if np.any(np.arange(max(0,n-w),n)%m==i) else 0 for i in range(m)])
 sf=(sf-np.mean(sf))*shrink
 ds=z-sf[np.arange(n)%m]
 level=np.median(ds[-min(m,n):]); slope=0
 if n>=2*m:slope=(np.mean(ds[-m:])-np.mean(ds[-2*m:-m]))/m
 level+=slope*(m-1)/2*trend
 out=level+slope*trend*np.cumsum(damp**np.arange(1,h+1))+sf[np.arange(n,n+h)%m]
 return np.exp(out)

def predict(y,h,m,spec):
 kind=spec[0];y=np.asarray(y,float)
 if kind=='base':
  from forecast import baseline
  return baseline(y,h,m)
 if kind=='naive':return np.full(h,y[-1])
 if kind=='mean':return np.full(h,np.mean(y[-min(len(y),int(spec[1]*m)):]))
 if kind=='median':return np.full(h,np.median(y[-min(len(y),int(spec[1]*m)):]))
 if kind=='snaive':return np.resize(y[-m:],h)
 if kind=='reg':return regression(y,h,m,*spec[1:])
 if kind=='season':return seasonal(y,h,m,*spec[1:])
 if kind=='sf':
  from statsforecast.models import AutoETS,AutoTheta,AutoARIMA,Theta,DynamicOptimizedTheta
  meth,window,log=spec[1:]; yy=y[-int(window*m):] if window else y
  scale=np.mean(yy);yy=np.log(np.maximum(yy/scale,1e-8)) if log else yy/scale
  if meth=='arima':model=AutoARIMA(season_length=m,max_p=3,max_q=3,max_P=1,max_Q=1,nmodels=30)
  elif meth=='theta':model=AutoTheta(season_length=m,decomposition_type='additive' if log else 'multiplicative')
  elif meth=='dot':model=DynamicOptimizedTheta(season_length=m,decomposition_type='additive' if log else 'multiplicative')
  else:
   code,damp=meth.split('_');model=AutoETS(season_length=m,model=code,damped=None if damp=='N' else bool(int(damp)))
  r=model.forecast(yy,h=h)['mean']
  return np.exp(np.clip(r,-20,20))*scale if log else r*scale
 raise ValueError(spec)

def specs():
 s=[('base',),('naive',),('snaive',)]
 for w in [.25,.5,1,2]:
  for k in ['mean','median']:s.append((k,w))
 for w in [2,3,4,0]:
  for log in [True,False]:
   for trend,damp in [(0,1),(.5,.95),(1,.9),(1,1)]:
    s.append(('reg',w,trend,damp,log,.3,True))
 for w in [2,3,5]:
  for tr in [0,.5,1]:
   for sh in [.5,1]:s.append(('season',w,tr,.95,sh))
 for meth in ['ZZZ_N','AAN_1','AAN_0','ANN_N','AAA_1','AAA_0','theta','dot','arima']:
  for log in [False,True]:
   s.append(('sf',meth,0,log))
 return s
