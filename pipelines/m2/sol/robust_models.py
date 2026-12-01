import numpy as np,json
from scipy.optimize import linprog
from scipy.stats import theilslopes

def robust_predict(y,h,s):
 y=np.maximum(np.asarray(y,float),1e-8);n=len(y);out={};t=np.arange(n);z=np.log(y)
 for k in [s,2*s,0]:
  v=y[-k:] if k else y;v=np.sort(v);w=1/v;wm=v[np.searchsorted(np.cumsum(w),w.sum()*.5)]
  out[f'wmedian{k//s}']=np.repeat(wm,h)
  out[f'median{k//s}']=np.repeat(np.median(v),h)
 for win in [2,4,0]:
  k=min(n,win*s if win else n);zz=z[-k:];tt=t[-k:];tf=np.arange(n,n+h);slope=theilslopes(zz)[0]
  for damp in [0.,.5,1.]:
   growth=slope*damp;det=zz-growth*tt;level=np.median(det)
   seas=np.array([np.median(det[tt%s==j])-level if np.any(tt%s==j) else 0 for j in range(s)])
   for c in [.5,1.]:out[f'rob{win}_{damp}_{c}']=np.exp(level+growth*tf+c*seas[tf%s])
  # MAPE-optimal linear seasonal fit with ridge shrink to stable seasonal location
  for seasonal in [False,True]:
   X=np.stack([np.ones(k),(tt-(n-1))/s]+([(tt%s==j).astype(float) for j in range(s-1)] if seasonal else []),1)
   xf=np.stack([np.ones(h),np.cumsum(.95**np.arange(1,h+1))/s]+([(tf%s==j).astype(float) for j in range(s-1)] if seasonal else []),1)
   for q in [.3,.5]:
    d=X.shape[1];cost=np.r_[np.zeros(d),np.repeat(q,k),np.repeat(1-q,k)]
    res=linprog(cost,A_eq=np.c_[X,np.eye(k),-np.eye(k)],b_eq=zz,bounds=[(None,None)]*d+[(0,None)]*(2*k),method='highs')
    if res.success:out[f'quant{win}_{seasonal}_{q}']=np.exp(xf@res.x[:d])
 return {k:np.clip(v,y.min()*.1,y.max()*5) for k,v in out.items()}
