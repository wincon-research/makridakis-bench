import numpy as np
from forecast import baseline,seasonal
FREQ={'YEARLY':0,'QUARTERLY':1,'MONTHLY':2,'OTHER':3}
CATS={'MICRO':0,'MACRO':1,'INDUSTRY':2,'FINANCE':3,'DEMOGRAPHIC':4,'OTHER':5}

def make_features(y,h,m,freq,cat):
 y=np.asarray(y,dtype=float);n=len(y);scale=max(np.mean(np.abs(y[-max(8,m*2):])),1e-6);z=y/scale
 context=np.full(48,np.nan);context[-min(n,48):]=z[-48:]
 static=[FREQ.get(freq,3),CATS.get(cat,5),m,n,np.log1p(scale),np.mean(z),np.std(z),np.min(z),np.max(z)]
 static+=list(context[::-1])
 for w in [3,6,8,12,18,24,36,48,1000]:
  v=z[-w:];a=np.arange(len(v));slope=np.polyfit(a,v,1)[0] if len(v)>1 else 0
  static += [np.mean(v),np.median(v),np.std(v),np.min(v),np.max(v),slope]
 for lag in [1,2,3,4,6,8,12,24]:
  static += [np.mean(np.abs(np.diff(z[-max(8,lag*2):],n=1))),np.corrcoef(z[lag:],z[:-lag])[0,1] if n>lag+3 and np.std(z[lag:])>1e-8 and np.std(z[:-lag])>1e-8 else 0]
 theta=baseline(y,h,m)/scale
 zd,s=seasonal(y,m);zd/=scale
 st=np.array(static)
 feats=[]
 for k in range(h):
  ix=(n+k)%m;inds=np.arange(n)[np.arange(n)%m==ix]
  seas=z[inds];sadj=zd[-1]*s[ix]
  drift=(z[-1]-z[0])/max(1,n-1)
  dyn=[k+1,(k+1)/h,h,ix,theta[k],z[-1],z[-1]+drift*(k+1),sadj,s[ix]]
  dyn += [seas[-j] if len(seas)>=j else np.nan for j in [1,2,3,4]]
  dyn += [np.mean(seas[-j:]) for j in [2,3,4,1000]]
  for w in [3,6,12,24]:
   v=zd[-w:];a=np.arange(len(v));b=np.polyfit(a,v,1) if len(v)>1 else [0,v[-1]]
   for damp in [.8,.95]:dyn += [(np.polyval(b,len(v)-1)+b[0]*np.sum(damp**np.arange(1,k+2)))*s[ix]]
  feats.append(np.r_[st,dyn])
 return np.asarray(feats,dtype=np.float32),scale
