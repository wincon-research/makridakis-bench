import numpy as np, warnings
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from scipy.stats import theilslopes
warnings.filterwarnings('ignore')

def clean(y):
 y=np.asarray(y,float); good=np.isfinite(y)
 if not good.all():y=np.interp(np.arange(len(y)),np.where(good)[0],y[good])
 return np.maximum(y,1e-8)

def regress(y,h,s,window=0,log=True,damp=1.,season=True,ridge=1.):
 y=clean(y);n=len(y);k=min(n,window or n);z=np.log(y) if log else y/np.mean(y[-s:]);t=np.arange(n);future=np.arange(n,n+h)
 # Penalized seasonal fixed effects and local trend
 def design(t):
  a=[np.ones(len(t)),(t-(n-1))/s]
  if season:a.extend([(t%s==j).astype(float) for j in range(s)])
  return np.array(a).T
 X=design(t[-k:]);Y=z[-k:];pen=np.ones(X.shape[1])*ridge;pen[0]=1e-8;pen[1]=ridge*.1
 b=np.linalg.solve(X.T@X+np.diag(pen),X.T@Y)
 xf=design(future);xf[:,1]=np.cumsum(damp**np.arange(1,h+1))/s
 p=xf@b
 return np.exp(np.clip(p,-20,30)) if log else p*np.mean(y[-s:])

def all_stats(y,h,s):
 y=clean(y);n=len(y);out={}
 out['last']=np.repeat(y[-1],h)
 for k in [3,6,12,24]:out['mean'+str(k)]=np.repeat(np.mean(y[-k:]),h)
 out['snaive']=np.resize(y[-min(s,n):],h)
 for years in [2,3,5]:
  for rate in [0.,.5,1.]:
   w=min(n,years*s);z=np.log(y);t=np.arange(n)
   growth=np.clip(np.polyfit(t[-w:],z[-w:],1)[0],-.05,.07)*rate
   det=z-growth*t
   seas=np.array([np.mean(det[np.where(t%s==j)[0][-years:]]) if np.any(t%s==j) else det[-1] for j in range(s)])
   out[f'savg{years}t{rate}']=np.exp(seas[(n+np.arange(h))%s]+growth*(n+np.arange(h)))
 for log in [True,False]:
  for win in [s*2,s*3,s*5,0]:
   for damp in [0.,.9,1.]:
    for seasonal in [False,True]:
     name=f'reg_{log}_{win//s}_{damp}_{seasonal}'
     out[name]=regress(y,h,s,win,log,damp,seasonal,2.)
 for log in [False,True]:
  scale=np.mean(y);z=np.log(y) if log else y/scale
  for trend in [None,'add']:
   for seas in [None,'add']+([] if log else ['mul']):
    for damp in ([False,True] if trend else [False]):
     name=f'ets_{log}_{trend}_{seas}_{damp}'
     try:
      m=ExponentialSmoothing(z,trend=trend,damped_trend=damp,seasonal=seas,seasonal_periods=s if seas else None,initialization_method='estimated').fit(optimized=True,remove_bias=False)
      p=m.forecast(h);out[name]=np.exp(p) if log else p*scale
     except:out[name]=out['mean12']
 # damped robust theta / drift
 for win in [s,2*s,4*s]:
  z=np.log(y);k=min(win,n);slope=np.median(np.diff(z[-k:]));ls=np.polyfit(np.arange(k),z[-k:],1)[0]
  for rate in [.5,1.]:
   out[f'drift{win//s}_{rate}']=y[-1]*np.exp(np.clip(ls,-.04,.05)*rate*np.cumsum(.96**np.arange(1,h+1)))
 return {k:np.clip(np.nan_to_num(v,nan=np.mean(y[-s:]),posinf=y.max()*3),y.min()*.1,y.max()*5) for k,v in out.items()}
