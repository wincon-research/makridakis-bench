import numpy as np
from statlib import predict as _predict
import json
_CACHE={}
def predict(y,h,m,base):
 key=(np.asarray(y,dtype=float).tobytes(),h,m,json.dumps(base))
 if key not in _CACHE:_CACHE[key]=_predict(y,h,m,base)
 return _CACHE[key]

def cross_predict(records,i,histories,groups,base,ratio_win=2,ratio_trend=.5,threshold=.6,recent=False):
 r=records[i];m=r['season_length'];h=r['horizon'];y=np.asarray(histories[i],float);n=len(y);refs=[]
 for j,rj in enumerate(records):
  if i==j or groups[i]!=groups[j] or rj['season_length']!=m:continue
  yj=np.asarray(histories[j],float);w=min(len(y),len(yj),max(12,m) if recent else 4*m)
  if w<12:continue
  a=np.diff(np.log(np.maximum(y[-w:],1e-8)));b=np.diff(np.log(np.maximum(yj[-w:],1e-8)))
  corr=np.corrcoef(a,b)[0,1]
  if corr>=threshold:refs.append((corr,j))
 if not refs:return predict(y,h,m,base)
 refs=sorted(refs,reverse=True)[:2];ps=[];weights=[]
 for corr,j in refs:
  yj=np.asarray(histories[j],float);p=predict(yj,h,m,base)
  w=min(n,len(yj),int(ratio_win*m));z=np.log(np.maximum(y[-w:],1e-8)/np.maximum(yj[-w:],1e-8));t=np.arange(w)
  slope=np.polyfit(t,z,1)[0] if w>=4 else 0;slope=np.clip(slope,-.05,.05)
  level=np.median(z[-min(m,w):]-slope*np.arange(-min(m,w)+1,1))
  ratio=np.exp(level+slope*ratio_trend*np.cumsum(.95**np.arange(1,h+1)))
  ps.append(p*ratio);weights.append(corr**4)
 return np.average(ps,axis=0,weights=weights)
