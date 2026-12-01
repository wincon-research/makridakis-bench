import numpy as np
from numba import njit
from core import candidates,seasonal,ses_fit
@njit(cache=True)
def extra(y,h,m,f):
 n=len(y);out=np.zeros((12,h));s,flag=seasonal(y,m);z=y.copy()
 for t in range(n):z[t]=y[t]/s[t%m]
 # robust local levels and log-scale theta
 for k in range(h):
  sf=s[(n+k)%m]
  out[0,k]=np.median(z[-min(n,max(m,h)):])*sf
  out[1,k]=np.median(z[-min(n,3):])*sf
  out[2,k]=np.median(z[-min(n,2*h):])*sf
  out[3,k]=np.mean(z[-min(n,max(m,h)):])*sf
 # optimized damped Holt, fit trailing history to limit ancient regimes
 zz=z[-min(n,300):];nn=len(zz);best=1e300;bl=zz[-1];bb=0.;bp=.9
 for a in (.1,.3,.5,.7,.9):
  for beta in (.01,.05,.15,.3):
   for phi in (.8,.9,.95,.98):
    l=zz[0];b=(zz[min(nn-1,3)]-zz[0])/max(1,min(nn-1,3));err=0.
    for t in range(1,nn):
     e=zz[t]-(l+phi*b);l=l+phi*b+a*e;b=phi*b+beta*a*e
     err+=e*e
    if err<best:best=err;bl=l;bb=b;bp=phi
 for k in range(h):out[4,k]=(bl+bb*bp*(1-bp**(k+1))/(1-bp))*s[(n+k)%m]
 # alternate long seasonal periods, level-corrected
 period=168 if f==5 else (52 if f==3 else (7 if f==4 else m))
 for k in range(h):
  raw=y[-1];avg=y[-1];adj=0.;ratio=1.
  if n>=period:
   raw=y[n-period+k%period];avg=raw
   if n>=2*period:avg=.7*raw+.3*y[n-2*period+k%period]
   win=min(h,period)
   if n>=period+win:
    adj=np.mean(y[-win:])-np.mean(y[-win-period:-period]);ratio=np.mean(y[-win:])/max(1e-8,np.mean(y[-win-period:-period]))
  out[5,k]=raw;out[6,k]=avg;out[7,k]=raw+adj;out[8,k]=avg+.75*adj;out[9,k]=raw*min(2.,max(.5,ratio))
 # trend shrink using recent half-horizon mean changes
 win=min(max(2,h),n//2);trend=(np.mean(z[-win:])-np.mean(z[-2*win:-win]))/win
 lev,a=ses_fit(z)
 for k in range(h):
  out[10,k]=(lev+trend*.9*(1-.9**(k+1))/.1)*s[(n+k)%m]
  out[11,k]=np.mean(y[-min(n,h):])
 if np.min(y)>=0:out=np.maximum(out,0.)
 return out
