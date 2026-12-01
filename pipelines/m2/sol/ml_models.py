import numpy as np
from stats_models import clean

def feature(y,h,s,group=0):
 y=clean(y);n=len(y);scale=np.mean(y[-min(s,n):]);z=np.log(y/scale);tt=np.arange(n);future=np.arange(n,n+h)
 lag=np.pad(z[-24:],(max(0,24-n),0),mode='edge')
 f=list(lag)
 for k in [3,6,12,24,48]:
  x=z[-k:];f.extend([x.mean(),x.std(),np.median(x),np.polyfit(np.arange(len(x)),x,1)[0] if len(x)>1 else 0.])
 f.extend([s/12,np.log(n)/5]+[float(group==i) for i in range(6)])
 arr=[]
 for step in range(h):
  phase=(n+step)%s; vals=z[tt%s==phase][-4:]; seasonal=np.mean(vals) if len(vals) else 0.
  vals2=z[tt%s==phase][-2:];lastseas=vals[-1] if len(vals) else 0.
  x=[(step+1)/s,(step+1)/15,np.sin(2*np.pi*phase/s),np.cos(2*np.pi*phase/s),seasonal,lastseas,np.mean(vals2) if len(vals2) else 0.]
  # Forecast features with seasonality adjusted to recent level
  for k in [s,2*s,3*s]:
   k=min(k,n);slope=np.polyfit(np.arange(k),z[-k:],1)[0] if k>1 else 0.;x.extend([slope*(step+1+(min(s,n)-1)/2),np.clip(slope,-.05,.05)*(step+1)])
  arr.append(f+x)
 return np.asarray(arr,np.float32),scale

def get_groups(rows,context):
 groups={sid:i+1 for i,g in enumerate(context.get('groups',[])) for sid in g['series']}
 return [groups.get(r['series_id'],0) for r in rows]

def dataset(rows,cuts,groups,stride=2):
 X=[];Y=[];W=[]
 for j,(r,end) in enumerate(zip(rows,cuts)):
  y=np.array(r['y'][:end]);s=r['season_length'];h=r['horizon'];xx=[];yy=[]
  for cut in range(max(s+2,12),len(y),stride):
   hh=min(h,len(y)-cut);f,scale=feature(y[:cut],hh,s,groups[j]);xx.append(f);yy.extend(np.log(np.maximum(y[cut:cut+hh],1e-8)/scale))
  if xx:
   x=np.concatenate(xx);X.append(x);Y.extend(yy);W.extend([1/len(yy)]*len(yy))
 X=np.concatenate(X);Y=np.array(Y,np.float32);W=np.array(W,np.float32);W/=W.mean()
 return X,Y,W
