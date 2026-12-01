import numpy as np
from numba import njit

@njit(cache=True)
def seasonal(y,m):
 n=len(y); s=np.ones(m)
 if m<=1 or n<3*m: return s,False
 mu=np.mean(y); den=np.sum((y-mu)**2)
 if den<1e-16: return s,False
 ac=np.zeros(m+1)
 for k in range(1,m+1): ac[k]=np.sum((y[k:]-mu)*(y[:-k]-mu))/den
 test=1.645*np.sqrt((1+2*np.sum(ac[1:m]**2))/n)
 if abs(ac[m])<=test: return s,False
 counts=np.zeros(m)
 for t in range(m//2,n-m//2):
  if m%2==0:
   avg=(np.sum(y[t-m//2:t+m//2])+0.5*(y[t+m//2]-y[t-m//2]))/m
  else: avg=np.mean(y[t-m//2:t+m//2+1])
  if avg>1e-10:
   s[t%m]+=y[t]/avg; counts[t%m]+=1
 for k in range(m):
  if counts[k]>0:s[k]=(s[k]-1)/counts[k]
  else:s[k]=1
 v=np.mean(s)
 if v>0:s=s/v
 for k in range(m):s[k]=max(0.2,min(5.,s[k]))
 return s,True

@njit(cache=True)
def ses_fit(y):
 best=1e300; lev=y[-1]; alpha=0.5
 for a in (0.02,0.05,0.1,0.2,0.3,0.5,0.7,0.9,0.99):
  l=y[0]; err=0.
  for t in range(1,len(y)):
   err+=(y[t]-l)**2; l+=a*(y[t]-l)
  if err<best:best=err;lev=l;alpha=a
 return lev,alpha

@njit(cache=True)
def candidates(y,h,m):
 n=len(y); out=np.zeros((10,h)); s,flag=seasonal(y,m)
 z=y.copy()
 for t in range(n): z[t]=y[t]/s[t%m]
 lev,a=ses_fit(z)
 b=0.
 if n>1:
  xm=(n-1)/2.; ym=np.mean(z)
  for t in range(n):b+=(t-xm)*(z[t]-ym)
  b/=n*(n*n-1)/12.
 recent=max(3,min(n, max(h,2*m)))
 br=0.; zr=z[-recent:]; xm=(recent-1)/2.; ym=np.mean(zr)
 for t in range(recent):br+=(t-xm)*(zr[t]-ym)
 br/=recent*(recent*recent-1)/12.
 # damped local trend based on robust slope across recent window
 for k in range(h):
  sf=s[(n+k)%m]
  out[0,k]=y[-1]
  out[1,k]=z[-1]*sf
  out[2,k]=lev*sf
  out[3,k]=(lev+0.5*b*(k+(1-(1-a)**n)/a))*sf
  out[4,k]=(lev+br*0.9*(1-0.9**(k+1))/0.1)*sf
  out[5,k]=y[n-m+k%m] if n>=m else y[-1]
  out[6,k]=(z[-1]+b*(k+1))*sf
  out[7,k]=(lev+0.25*b*(k+(1-(1-a)**n)/a))*sf
  out[8,k]=np.mean(y[-min(n,max(m,3)):])
  out[9,k]=(lev+0.5*br*(k+(1-(1-a)**n)/a))*sf
 if np.min(y)>=0:
  out=np.maximum(out,0.)
 return out
