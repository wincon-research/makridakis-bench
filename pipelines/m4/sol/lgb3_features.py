import numpy as np
from numba import njit
from datautils import features
from extra_stats import extra
@njit(cache=True)
def feats3(y,h,m,f,cat):
 x,c,l,s=features(y,h,m,f,cat);e=extra(y,h,m,f)
 xx=np.zeros((h,x.shape[1]+12+12),np.float32);xx[:,:x.shape[1]]=x
 period=168 if f==5 else (52 if f==3 else (7 if f==4 else m))
 for k in range(h):
  for j in range(12):xx[k,x.shape[1]+j]=(e[j,k]-l)/s
  for j in range(12):
   lag=(j+1)*period-k%period
   xx[k,x.shape[1]+12+j]=(y[-lag]-l)/s if lag>0 and lag<=len(y) else 0.
 base=np.zeros(h)
 if f==0:base=.5*c[4]+.5*c[6]
 elif f==1:base=.7*c[3]+.3*c[2]
 elif f==2:base=.5*c[3]+.5*c[2]
 elif f==3:base=.5*c[2]+.5*c[8]
 elif f==4:base=c[0]
 else:base=.5*e[9]+.5*c[5]
 return xx,(base-l)/s,l,s
