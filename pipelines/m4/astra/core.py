import numpy as np
from numba import njit

@njit(cache=True)
def deseason(y,m):
 n=len(y); s=np.ones(m); z=y.copy()
 if m<=1 or n<3*m or np.min(y)<=0:return z,s
 mu=np.mean(y); den=np.sum((y-mu)**2)
 if den<1e-12:return z,s
 ac=0.; ss=0.
 for k in range(1,m+1):
  a=np.sum((y[k:]-mu)*(y[:-k]-mu))/den
  if k<m:ss+=a*a
  else:ac=a
 if abs(ac)<=1.645*np.sqrt((1+2*ss)/n):return z,s
 sums=np.zeros(m); cnt=np.zeros(m)
 for t in range(m//2,n-m//2):
  if m%2==0:
   ma=(np.sum(y[t-m//2:t+m//2+1])-.5*(y[t-m//2]+y[t+m//2]))/m
  else:ma=np.mean(y[t-m//2:t+m//2+1])
  if ma>0:sums[t%m]+=y[t]/ma;cnt[t%m]+=1
 for j in range(m):
  if cnt[j]>0:s[j]=sums[j]/cnt[j]
 s=s/np.mean(s)
 for t in range(n):z[t]=y[t]/max(.05,s[t%m])
 return z,s

@njit(cache=True)
def theta(y,h,m):
 z,s=deseason(y,m); n=len(z)
 best=1e100; lev=z[0]; alpha=.5
 for a in [.02,.05,.1,.15,.2,.3,.4,.5,.65,.8,.95,.999]:
  l=z[0];err=0.
  for t in range(1,n):
   err+=(z[t]-l)**2;l=a*z[t]+(1-a)*l
  if err<best:best=err;lev=l;alpha=a
 slope=0.
 if n>1:
  mid=(n-1)/2
  for t in range(n):slope+=(t-mid)*z[t]
  slope/=n*(n*n-1)/12
 out=np.empty(h)
 for k in range(h):out[k]=(lev+.5*slope*(k+1+(1-(1-alpha)**n)/alpha))*s[(n+k)%m]
 return out

@njit(cache=True)
def ses(z):
 n=len(z);best=1e100;lev=z[-1];alpha=.5
 for a in [.02,.05,.1,.2,.3,.5,.7,.9,.999]:
  l=z[0];err=0.
  for t in range(1,n):
   err+=(z[t]-l)**2;l=a*z[t]+(1-a)*l
  if err<best:best=err;lev=l;alpha=a
 return lev,alpha

@njit(cache=True)
def holt(z,h):
 n=len(z);best=1e100;bl=z[-1];bb=0.;bp=.9
 for a in [.1,.3,.6,.9]:
  for b in [.0,.03,.1,.3]:
   for phi in [.8,.9,.98,1.]:
    l=z[0];tr=(z[min(n-1,3)]-z[0])/min(n-1,3) if n>1 else 0.;err=0.
    for t in range(1,n):
     pr=l+phi*tr;err+=(z[t]-pr)**2
     nl=a*z[t]+(1-a)*pr;tr=b*(nl-l)+(1-b)*phi*tr;l=nl
    if err<best:best=err;bl=l;bb=tr;bp=phi
 out=np.empty(h);d=0.
 for k in range(h):d+=bp**(k+1);out[k]=bl+bb*d
 return out

@njit(cache=True)
def candidates(y,h,m):
 n=len(y);z,s=deseason(y,m);p=np.empty((h,10));lev,alpha=ses(z)
 th=theta(y,h,m);ho=holt(z,h)
 zr=z[max(0,n-max(2*h,3*m)):];thr=theta(zr,h,1)
 # recent linear trend with stable anchoring
 w=min(n,max(h,2*m));xx=np.arange(w);zm=np.mean(z[-w:]);slope=0.
 if w>1:slope=np.sum((xx-(w-1)/2)*z[-w:])/(w*(w*w-1)/12)
 for k in range(h):
  sf=s[(n+k)%m]
  p[k,0]=th[k];p[k,1]=lev*sf;p[k,2]=ho[k]*sf;p[k,3]=thr[k]*sf
  p[k,4]=z[-1]*sf;p[k,5]=y[n-m+(k%m)] if n>=m else y[-1]
  p[k,6]=np.mean(y[-min(n,m):]);p[k,7]=np.median(y[-min(n,max(m,h)):])
  p[k,8]=(zm+slope*((w-1)/2+min(k+1,h)*.8))*sf
  p[k,9]=np.mean(z[-min(n,max(2,m)):])*sf
 if np.min(y)>=0:p=np.maximum(p,0.)
 return p

@njit(cache=True)
def feature(y,h,m,cat,freq):
 n=len(y);p=candidates(y,h,m);norm=max(np.mean(np.abs(y[-min(n,max(2*h,3*m)):])),1e-6)
 z=y/norm; pp=p/norm
 # 48 lag values + statistics at 7 windows + model predictions
 f=np.empty((h,115));base=np.zeros(94)
 base[0]=np.log1p(n);base[1]=m;base[2]=cat;base[3]=freq;base[4]=np.log1p(norm)
 for j in range(48):base[5+j]=z[max(0,n-1-j)]
 j=53
 for w in [3,6,12,24,48,96,192]:
  zz=z[-min(n,w):];ww=len(zz)
  base[j]=np.mean(zz);base[j+1]=np.std(zz);base[j+2]=np.min(zz);base[j+3]=np.max(zz)
  base[j+4]=(zz[-1]-zz[0])/max(1,ww-1);j+=5
 base[88]=np.mean(np.abs(z[1:]-z[:-1])) if n>1 else 0.
 base[89]=np.mean(np.abs(z[m:]-z[:-m])) if n>m else base[88]
 base[90]=np.min(z);base[91]=np.max(z);base[92]=np.mean(z);base[93]=np.std(z)
 for k in range(h):
  f[k,:94]=base
  f[k,94]=k+1;f[k,95]=(k+1)/h;f[k,96]=(n+k)%m
  f[k,97]=z[max(0,n-m+(k%m))];f[k,98]=z[max(0,n-2*m+(k%m))]
  f[k,99]=z[-1];f[k,100]=h
  f[k,101:111]=pp[k]
  f[k,111]=np.sin(2*np.pi*(n+k)/m);f[k,112]=np.cos(2*np.pi*(n+k)/m)
  f[k,113]=np.std(pp[k]);f[k,114]=np.mean(pp[k])
 return f.astype(np.float32),norm,p
