import numpy as np,pandas as pd
from scipy.linalg import solve
from calendar_model import design

def components(ag,cal,c,half=730,order=2,ridge=.3):
 x,pen=design(cal,c,28,order);start=max(0,c-3*365);idx=np.arange(start,c);weight=np.exp((idx-c)*np.log(2)/half);weight*=cal.iloc[idx].event_name_1.fillna('').values!='Christmas';logy=np.log(np.maximum(ag[:,idx],1));xt=x[idx];coef=solve((xt.T*weight)@xt+np.diag(pen*ridge),(xt.T*weight)@logy.T,assume_a='pos');fitted=x@coef;res=logy.T-fitted[idx];variance=np.minimum(np.mean(res[-182:]**2,axis=0),.1);return fitted[c:c+28].T,res,variance

def extended_predict(comp,window=28,method='mean',trend=0):
 fit,res,var=comp;r=res[-window:]
 if method=='mean':bias=r.mean(0)
 elif method=='median':bias=np.median(r,axis=0)
 elif method=='trimmed':
  lo,hi=np.percentile(r,[15,85],axis=0);bias=np.clip(r,lo,hi).mean(0)
 elif method=='exp':
  r=res[-182:];w=np.exp(np.arange(-len(r),0)*np.log(2)/window);bias=np.average(r,weights=w,axis=0)
 delta=np.median(res[-window//2:],axis=0)-np.median(res[-window:-window//2],axis=0);bias+=trend*delta
 return np.exp(fit+bias[:,None]+.25*var[:,None])
if __name__=='__main__':
 import json
 from data import load,Metric
 from aggregate import aggregate
 from reconcile_cv import rec_sep
 y,m,cal,p=load(cache=True);g,ag,meta=aggregate(y,m);results=[]
 for cut in [28,56,364]:
  c=y.shape[1]-cut;metric=Metric(y,m,p,c);comp=components(ag,cal,c);base=np.mean([np.load('/tmp/research/direct'+str(cut)+str(ep)+'_val.npy') for ep in range(8,18)],axis=0)
  for win in [14,28,42,56]:
   for method in ['mean','median','trimmed','exp']:
    for trend in [0,.25,.5]:
     ap=extended_predict(comp,win,method,trend)
     for lev in [.25,.5,.75,1]:
      for scale in [1,1.02,1.04]:
       sc=metric.score(rec_sep(base*scale,ap,g,lev,1));results.append([cut,win,method,trend,lev,scale,sc])
  print('DONE',cut,flush=True)
 z=pd.DataFrame(results,columns=['cut','win','method','trend','level','scale','score']);print(z.groupby(['win','method','trend','level','scale']).score.mean().sort_values().head(35).to_string(),flush=True);json.dump(results,open('/work/calendar_extended_cv.json','w'))
