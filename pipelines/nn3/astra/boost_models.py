import numpy as np
from global_models import features

def boost_features(y,h):
 y=np.asarray(y,float);X,scale=features(y,h);z=y/scale;n=len(y);t=np.arange(n)
 # Moving-average seasonal factors, normalized within every annual block.
 smooth=np.convolve(z,np.r_[.5,np.ones(11),.5]/12,'valid')
 mid=z[6:n-6];rat=mid/np.maximum(smooth,.01)
 phase=np.arange(6,n-6)%12
 seas=np.array([np.median(rat[phase==j][-5:]) if np.any(phase==j) else 1 for j in range(12)])
 seas/=seas.mean();seas=np.clip(seas,.03,8)
 resid=z-seas[t%12];ss=max(0,1-np.var(resid)/max(np.var(z),.001));ss=max(0,min(1,(ss-12/max(n,13))/(1-12/max(n,13))))
 profile=1+ss*(seas-1);ds=z/profile[t%12]
 fut=profile[(n+np.arange(h))%12];level=np.median(ds[-12:]);base=fut*level
 dsfeat=np.array([ds[-j] if j<=n else ds.mean() for j in range(1,37)])
 extra=np.r_[dsfeat,[ds[-k:].mean() for k in [3,6,12,24,36]],ss,np.var(z),np.var(resid)]
 X=np.column_stack([X,np.tile(extra,(h,1)),fut,base])
 return X,scale,np.clip(base,.03,10)
