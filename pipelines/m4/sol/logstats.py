import numpy as np
from numba import njit
from core import seasonal,ses_fit,candidates
@njit(cache=True)
def logstats(y,h,m):
 n=len(y);s,flag=seasonal(y,m);z=y.copy()
 for t in range(n):z[t]=y[t]/s[t%m]
 out=np.zeros((5,h));scale=max(np.mean(np.abs(z)),1e-6);ly=np.log(np.maximum(z,.01*scale));lev,a=ses_fit(ly);nn=len(ly);xm=(nn-1)/2;mu=np.mean(ly);b=0.
 for t in range(nn):b+=(t-xm)*(ly[t]-mu)
 if nn>1:b/=nn*(nn*nn-1)/12
 for k in range(h):
  out[0,k]=np.exp(min(20.,lev))*s[(n+k)%m]
  out[1,k]=np.exp(min(20.,lev+.5*b*(k+(1-(1-a)**nn)/a)))*s[(n+k)%m]
 # optimized damped Holt on log scale, and absolute-error Holt in levels
 for mode in range(2):
  zz=ly[-min(n,300):] if mode==0 else z[-min(n,300):];nn=len(zz);best=1e300;bl=zz[-1];bb=0.;bp=.9
  for alpha in (.1,.3,.5,.7,.9):
   for beta in (.01,.05,.15,.3):
    for phi in (.8,.9,.95,.98):
     l=zz[0];bt=(zz[min(nn-1,3)]-zz[0])/max(1,min(nn-1,3));err=0.
     for t in range(1,nn):
      e=zz[t]-(l+phi*bt);l=l+phi*bt+alpha*e;bt=phi*bt+beta*alpha*e;err+=e*e if mode==0 else abs(e)
     if err<best:best=err;bl=l;bb=bt;bp=phi
  for k in range(h):
   p=bl+bb*bp*(1-bp**(k+1))/(1-bp)
   if mode==0:p=np.exp(min(20.,p))
   out[2+mode,k]=p*s[(n+k)%m]
 # robust local slope
 win=min(n,max(12,2*h,2*m));zz=z[-win:];slopes=[]
 for t in range(win):
  for j in range(t+1,win):slopes.append((zz[j]-zz[t])/(j-t))
 b=np.median(np.array(slopes)) if len(slopes)>0 else 0.;lev=np.median(zz[-min(win,3):]-b*np.arange(-min(win,3)+1,1))
 for k in range(h):out[4,k]=(lev+.8*b*.9*(1-.9**(k+1))/.1)*s[(n+k)%m]
 if np.min(y)>=0:out=np.maximum(out,0.)
 out=np.minimum(out,max(1.,np.max(y))*10.)
 return out
