import numpy as np
CATS=['MACRO1','MACRO2','MICRO1','MICRO2','MICRO3','INDUST','DEMOGR']
def features(y,h,m,cat):
 y=np.asarray(y,float);n=len(y);k=min(n,max(m,3));s=max(np.mean(abs(y[-k:])),1e-8);z=y/s
 f=[m,n,np.log(s),CATS.index(cat) if cat in CATS else 7]
 # relative recent history, padded by first observation
 f+=list(np.pad(z[-48:],(max(0,48-n),0),constant_values=z[0]))
 # normalized aggregates and slopes, volatility, extrema
 for w in [2,3,4,6,8,12,18,24,36,48,1000]:
  q=z[-min(n,w):];m1=q.mean();slope=np.polyfit(np.arange(len(q)),q,1)[0] if len(q)>1 else 0
  f += [m1,np.std(q),np.min(q),np.max(q),np.median(q),slope,(q[-1]-q[0])/max(1,len(q)-1)]
 for lag in [1,2,3,4,6,12,24]:
  diff=z[lag:]-z[:-lag]
  f += [np.mean(diff[-max(m,3):]) if len(diff) else 0,np.std(diff[-max(m,3):]) if len(diff) else 0]
 # seasonal indices using moving average detrending
 seas=np.ones(m)
 if m>1 and n>=2*m:
  trend=np.convolve(z,np.ones(m)/m,'valid');mid=(m-1)/2
  tt=np.interp(np.arange(n),np.arange(len(trend))+mid,trend)
  ratios=z/np.maximum(tt,1e-6)
  for j in range(m):seas[j]=np.mean(ratios[np.arange(n)%m==j][-5:])
  seas/=seas.mean()
 x=np.tile(np.array(f,float),(h,1));future=[]
 for j in range(h):
  idx=(n+j)%m;sv=seas[idx];sn=z[n-m+(j%m)] if n>=m else z[-1]
  sl=[]
  for w in [max(4,m),max(8,2*m),max(12,3*m)]:
   q=z[-min(n,w):];b=np.polyfit(np.arange(len(q)),q,1)[0] if len(q)>1 else 0
   sl.extend([q.mean()+b*((len(q)-1)/2+(j+1)*.8),z[-1]+b*(j+1)*.8])
  future.append([j+1,(j+1)/h,(j+1)/m,np.sin(2*np.pi*idx/m),np.cos(2*np.pi*idx/m),sv,sn,sn/max(z[-1],1e-6),*sl])
 return np.nan_to_num(np.column_stack([x,np.array(future)]),nan=0,posinf=100,neginf=-100).astype('float32'),s
