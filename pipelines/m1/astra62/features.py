import numpy as np
from numba import njit

@njit(cache=True)
def slope(x):
 n=len(x)
 if n<=1:return 0.
 s=0.
 for i in range(n):s+=x[i]*(i-(n-1)/2)
 return s/(n*(n*n-1)/12)
@njit(cache=True)
def wquant(x,w,q):
 ii=np.argsort(x);t=np.sum(w)*q;s=0.
 for j in ii:
  s+=w[j]
  if s>=t:return x[j]
 return x[ii[-1]]
@njit(cache=True)
def decompose(x,m):
 n=len(x);t=np.arange(n)
 ss=np.zeros(m);s2=np.zeros(m)
 if m==1 or n<=3:return ss,s2,0.,0.
 # moving local linear fit to remove trends at endpoints, weighted-cycle means
 trend=np.zeros(n)
 for i in range(n):
  a=max(0,min(n-m,i-m//2));b=min(n,a+m);k=b-a
  xx=x[a:b]
  trend[i]=np.mean(xx)+slope(xx)*(i-(a+b-1)/2)*(0.65 if a==0 or b==n else 0.)
 res=x-trend
 for j in range(min(m,n)):
  v=res[j::m];w=np.exp((np.arange(len(v))-len(v)+1)*.18)
  ss[j]=(np.sum(v*w)/np.sum(w)*.7+wquant(v,w,.5)*.3)
  s2[j]=v[-1]
 ss-=np.mean(ss);s2-=np.mean(s2)
 rv=np.mean((res-ss[t%m])**2);sv=np.mean(ss**2)
 # empirical Bayes shrinkage of seasonal indices
 reps=n/m
 shrink=max(0.025,1-(rv+1e-10)*1.25/(max(0.35,reps-1)*sv+1e-10))
 if n<1.4*m:shrink*=.4
 return ss,s2,shrink,np.sqrt(rv)
@njit(cache=True)
def feat(y,m,h,c):
 n=len(y);x=np.log(np.maximum(y,1e-12));t=np.arange(n)
 s,s2,ss,rv=decompose(x,m)
 z=x-s[t%m]*ss
 dz=np.diff(z)
 if n<2:dz=np.zeros(1)
 sl=slope(z)
 # scale includes slow dynamics and local innovation
 sd=.0025+np.mean(np.abs(dz))*.5+np.median(np.abs(dz))*.25+abs(sl)*2+np.std(z[-min(n,2*h):])*.09
 ref=z[-min(n,3):].mean()
 # common features
 f=np.zeros(170);k=0
 f[c]=1.; k=7
 f[k]=m==1;f[k+1]=m==4;f[k+2]=m==12;k+=3
 for v in (np.log(n)/4,np.log(sd)/3,np.log(max(y[-1],1.e-12))/8.,ss,np.std(s)/sd,rv/sd,np.mean(np.abs(np.diff(x)))/sd if n>1 else 0.,np.mean(dz==0),np.max(np.abs(dz))/sd,np.log((np.std(z)+.001)/sd),np.std(z[-min(n,12):])/sd):
  f[k]=v;k+=1
 means=np.zeros(7);sls=np.zeros(7)
 for j,win in enumerate((2,4,7,12,24,48,n)):
  a=z[-min(n,win):]
  b=slope(a);av=np.mean(a);sls[j]=b;means[j]=av
  for v in ((av-ref)/sd,b/sd,np.mean(np.abs(a-av-b*(np.arange(len(a))-(len(a)-1)/2)))/sd):
   f[k]=v;k+=1
 for j in range(36):
  v=z[max(0,n-1-j)];f[k]=(v-ref)/sd;k+=1
 for j in range(24):
  v=x[max(0,n-1-j)];f[k]=(v-ref)/sd;k+=1
 for j in range(12):
  f[k]=s[(n+j)%m]/sd;k+=1
 # local level adaptive via autocorrelation of differenced des series
 mad=np.mean(np.abs(dz-np.median(dz)))+.00001
 noise2=np.mean((dz-np.mean(dz))**2)+1e-12
 lagcov=np.mean((dz[1:]-np.mean(dz))*(dz[:-1]-np.mean(dz)))/noise2 if n>3 else 0.
 alpha=min(.98,max(.16,1.0+min(0.,lagcov)*1.72))
 # blend trends over multiple time scales; adapt degree of shrinkage
 b=.38*sls[4]+.22*sls[3]+.26*sl+.14*sls[2]
 conf=min(1.,abs(b)/(mad+.001)*max(3.,np.sqrt(n)))
 b*=.48+.42*conf
 lev=z[0];lev2=z[0]
 for j in range(1,n):
  lev=(lev+b)*(1-alpha)+alpha*z[j]
  lev2=.78*(lev2+b)+.22*z[j]
 for v in (lagcov,alpha,(lev-ref)/sd,(lev2-ref)/sd,b/sd,np.std(dz)/sd,sd):
  f[k]=v;k+=1
 # empirical MAPE adjustment on deseasoned residuals around local trend
 errs=np.zeros(n)
 for j in range(n):
  win=min(n,7);a=max(0,min(n-win,j-win//2));u=z[a:a+win]
  errs[j]=z[j]-np.mean(u)-slope(u)*(j-a-(win-1)/2)
 shift=wquant(errs,np.exp(np.minimum(4.,-errs)),.5)-np.median(errs)
 bias=min(0.,-.5*np.mean(errs**2)+.5*shift)
 fut=np.zeros((h,20));anchor=np.zeros(h)
 for j in range(h):
  d=j+1;idx=(n+j)%m
  seas=ss*s[idx]
  p=lev+seas+b*(1-.95**d)/.05+bias
  anchor[j]=p
  kj=0
  for v in (d/h,np.sqrt(d/h),seas/sd,s[idx]/sd,s2[idx]/sd,ss, (x[max(0,n+j-(j//m+1)*m)]-ref)/sd,(p-ref)/sd,bias/sd,(lev-ref)/sd,b*d/sd):
   fut[j,kj]=v;kj+=1
  # cycle differences / lag estimates
  for i in range(3):
   pos=n+j-(j//m+1+i)*m
   fut[j,kj]=(x[max(0,pos)]-ref)/sd;kj+=1
 return f[:k], fut[:,:kj],anchor,sd
def get_feat(r,t=None):
 from common import cat
 y=np.array(r['y'][:t],dtype=float)
 f,u,a,sd=feat(y,r['season_length'],r['horizon'],cat(r))
 return np.clip(f,-15,15),np.clip(u,-15,15),a,sd
