import numpy as np

def cycle_predict(y,h,m,spec):
 _,cycles,growthwin,growthweight,season_shrink,quantile=spec
 y=np.maximum(np.asarray(y,float),1e-8);n=len(y);logy=np.log(y)
 if n>m:
  ratio=logy[m:]-logy[:-m];ratio=ratio[-min(len(ratio),max(3,int(growthwin*m))):]
  growth=np.quantile(ratio,quantile)*growthweight
 else:growth=0
 growth=np.clip(growth,-.5,.8)
 out=[]
 for k in range(h):
  tt=n+k;ix=tt-m
  while ix>=n:ix-=m
  vals=[];ww=[]
  for j in range(cycles):
   t=ix-j*m
   if t<0:break
   vals.append(logy[t]+growth*(tt-t)/m);ww.append(.7**j)
  out.append(np.average(vals,weights=ww) if vals else logy[-1])
 out=np.array(out)
 if season_shrink<1:
  level=np.mean(logy[-min(m,n):])+growth*(min(m,n)/2+np.arange(1,h+1))/m
  out=season_shrink*out+(1-season_shrink)*level
 return np.exp(out)

def cycle_specs():
 return [('cycle',c,w,g,s,q) for c in [1,2,3] for w in [.5,1,2] for g in [0,.5,1] for s in [.75,1] for q in [.4]]
