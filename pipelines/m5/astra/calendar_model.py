import numpy as np,pandas as pd
from scipy.linalg import solve
from aggregate import aggregate

def design(cal,cut,h,order=4):
 n=cut+h;cal=cal.iloc[:n];dt=pd.to_datetime(cal.date);t=np.arange(n);xs=[np.ones(n)];pen=[.01]
 def add(x,p):
  for v in np.atleast_2d(x):xs.append(v);pen.append(p)
 add(((t-cut)/365),20)
 for k in range(1,order+1):add(np.stack([np.sin(2*np.pi*dt.dt.dayofyear/365.25*k),np.cos(2*np.pi*dt.dt.dayofyear/365.25*k)]),5*k)
 for d in range(1,8):add((cal.wday==d).astype(float),1)
 for d in range(1,32):add((dt.dt.day==d).astype(float),15)
 for key in ['snap_CA','snap_TX','snap_WI']:
  add(cal[key].values,5)
  for d in range(1,8):add(((cal.wday==d)*cal[key]).values,20)
 ev=cal.event_name_1.fillna('none')
 for name in sorted(ev.unique()):
  if name=='none':continue
  z=(ev==name).astype(float).values
  for lag in [-1,0,1]:add(np.roll(z,lag),2 if lag==0 else 10)
 return np.stack(xs,1),np.asarray(pen)

def agg_calendar(ag,cal,c,half=180,order=4,ridge=1,correction=28):
 x,pen=design(cal,c,28,order);start=max(0,c-3*365);idx=np.arange(start,c);weight=np.exp((idx-c)*np.log(2)/half)
 # Known nearly-closed days should not distort regular demand seasonal estimates.
 valid=cal.iloc[idx].event_name_1.fillna('').values!='Christmas';weight*=valid
 logy=np.log(np.maximum(ag[:,idx],1));xt=x[idx];mat=(xt.T*weight)@xt+np.diag(pen*ridge);coef=solve(mat,(xt.T*weight)@logy.T,assume_a='pos');fitted=x@coef
 res=logy.T-fitted[idx];bias=np.average(res[-correction:],axis=0,weights=weight[-correction:]) if correction else np.zeros(len(ag))
 # Small lognormal correction is estimated only on recent training residuals.
 variance=np.minimum(np.mean(res[-182:]**2,axis=0),.1)
 pred=np.exp(fitted[c:c+28].T+bias[:,None]+.25*variance[:,None])
 return pred

def reconcile(bottom,agg,g,power):
 ab=np.zeros_like(agg);np.add.at(ab,g,bottom);ratio=np.clip(agg/(ab+1e-5),.5,2);return bottom*ratio[g]**power
if __name__=='__main__':
 import json
 from data import load,Metric
 y,m,cal,p=load(cache=True);g,ag,meta=aggregate(y,m);c=y.shape[1]-28;metric=Metric(y,m,p,c);base=.6*np.load('/work/nn_val.npy')+.4*np.load('/work/lgb1_val.npy');results=[]
 print('baseline',metric.score(base),flush=True)
 for half in [90,180,365,730]:
  for order in [2,4,6]:
   for ridge in [.3,1,3]:
    for corr in [14,28,56,84]:
     ap=agg_calendar(ag,cal,c,half,order,ridge,corr)
     for power in [.25,.5,.75,1]:
      pred=reconcile(base,ap,g,power);s=metric.score(pred);results.append([s,half,order,ridge,corr,power])
 best=sorted(results)[:20];print('BEST',best,flush=True);json.dump(sorted(results),open('/work/calendar_results.json','w'));s,half,order,ridge,corr,power=best[0];np.save('/work/calendar_val.npy',agg_calendar(ag,cal,c,half,order,ridge,corr))
