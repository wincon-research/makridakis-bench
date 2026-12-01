import numpy as np
from itertools import product
CONFIGS=list(product(['edge','classic','none'],[0,1],[6,12,24,48],[.5,1.],[.9,.98],[0,.5]))
NAMES=['loc_'+str(i) for i in range(len(CONFIGS))]
def local_preds(y,h,m,configs=None):
 y=np.asarray(y,float);n=len(y);configs=CONFIGS if configs is None else configs
 seas={};zz={};params={};pp=[]
 for method,log,k,trend,phi,shrink in configs:
  if method not in seas:
   if method=='none' or m<=1 or n<2*m:ss=np.ones(m)
   else:
    if method=='classic':
     # centered convolution with exact even-period averaging
     filt=np.ones(m)/m
     if m%2==0:filt=np.r_[.5,np.ones(m-1),.5]/m
     mu=np.convolve(y,filt,mode='valid');inds=np.arange(len(mu))+(len(filt)//2);ratio=y[inds]/np.maximum(mu,1e-9)
    else:
     mu=np.convolve(y,np.ones(m)/m,mode='valid');mu=np.pad(mu,(m//2,m-1-m//2),mode='edge')[:n];ratio=y/np.maximum(mu,1e-9);inds=np.arange(n)
    ss=np.array([np.median(ratio[(inds%m)==j][-5:]) if np.any(inds%m==j) else 1 for j in range(m)]);ss/=max(ss.mean(),1e-9)
   seas[method]=np.clip(ss,.01,100)
  key=(method,log);ss=seas[method];sf=ss[(n+np.arange(h))%m]
  if key not in zz:
   z=y/ss[np.arange(n)%m];z=np.log(np.maximum(z,1e-9)) if log else z;zz[key]=z
  z=zz[key];key2=(method,log,k)
  if key2 not in params:
   a=z[-min(k,n):];t=np.arange(len(a));sl,ic=np.polyfit(t,a,1);end=ic+sl*(len(a)-1)
   # local current value combines last three points after accounting for slope
   lev=np.mean(a[-min(3,len(a)):]-sl*np.arange(-min(3,len(a))+1,1));level=.65*lev+.35*end
   res=a-(ic+sl*t);noise=np.std(res)/(max(abs(np.mean(a)),1e-9)) if not log else np.std(res)
   if not log:sl=np.clip(sl,-abs(level)*.25,abs(level)*.25)
   else:sl=np.clip(sl,-.25,.25)
   params[key2]=(sl,level,noise)
  sl,level,noise=params[key2];p=level+sl*trend*np.cumsum(phi**np.arange(1,h+1))
  if log:p=np.exp(np.clip(p-shrink*noise**2,-20,30))*sf
  else:p=p*sf*np.exp(-shrink*noise**2)
  pp.append(np.clip(p,np.mean(y)*.0001,np.max(y)*20))
 return np.array(pp).T
