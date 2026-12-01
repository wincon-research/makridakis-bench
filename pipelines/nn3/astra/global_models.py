import numpy as np

def features(y,h,m=12):
 y=np.asarray(y,float);n=len(y);sc=max(np.mean(y[-24:]),1e-5);z=y/sc
 lag=np.array([z[-j] if j<=n else np.mean(z) for j in range(1,49)])
 means=[np.mean(z[-k:]) for k in [3,6,12,18,24,36,48,120]]
 stds=[np.std(z[-k:]) for k in [6,12,24,48,120]]
 med=[np.median(z[-k:]) for k in [6,12,24,48,120]]
 quant=[np.quantile(z[-36:],q) for q in [.1,.25,.75,.9]]
 diffs=[np.mean(np.diff(z[-k:])) for k in [6,12,24,48]]
 seasonal=np.array([np.mean(z[np.arange(n)%m==j][-3:]) for j in range(m)])
 seasonal/=max(np.mean(seasonal),1e-5)
 slope=[np.polyfit(np.arange(min(k,n)),z[-k:],1)[0] for k in [12,24,48]]
 base=np.r_[np.log(n),lag,means,stds,med,quant,diffs,slope]
 X=[]
 for j in range(1,h+1):
  same=[z[n+j-1-m*k] if 0<=n+j-1-m*k<n else np.nan for k in [1,2,3,4]]
  valid=np.array([v for v in same if np.isfinite(v)])
  seas=seasonal[(n+j-1)%m]
  X.append(np.r_[base,j,np.sin(2*np.pi*j/m),np.cos(2*np.pi*j/m),same,valid.mean() if len(valid) else 1.,np.median(valid) if len(valid) else 1.,seas])
 return np.array(X,dtype=np.float32),sc

def neural_context(y,L=48):
 y=np.asarray(y,dtype=np.float32);scale=max(y[-24:].mean(),1e-5);z=y/scale
 if len(z)<L:z=np.r_[np.repeat(z.mean(),L-len(z)),z]
 return z[-L:],scale
