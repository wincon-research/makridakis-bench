import numpy as np,math
from numba import njit
from local import decomp,seasonal
@njit(cache=True)
def _boc(x,s,h,scale,hazard,slopeprior=2.,growth=0.,nu=.8):
 n=len(x);u=np.arange(1,h+1)/s
 # Collapse Gaussian unknown intercept, slope and variance per segment into analytic marginal likelihood.
 logno=math.log(1-hazard);logyes=math.log(hazard);lp=np.empty(n+1);lp[0]=0.
 mxs=np.empty(n);ses=np.empty(n);bf=np.empty(n);inter=np.empty(n);tail=np.empty(n);nn=np.empty(n)
 psum=np.zeros(n+1);ptsum=np.zeros(n+1);psq=np.zeros(n+1)
 for i in range(n):
  psum[i+1]=psum[i]+x[i];ptsum[i+1]=ptsum[i]+x[i]*i/s;psq[i+1]=psq[i]+x[i]**2
 for t in range(1,n+1):
  for j in range(t):
   m=t-j;xs=psum[t]-psum[j];xt=ptsum[t]-ptsum[j]-xs*j/s;x2=psq[t]-psq[j]
   # prior follows recent average, jumps weakly penalized
   if j>0:
    aa=max(0,j-max(2,s//3));m0=(psum[j]-psum[aa])/(j-aa) 
    b0=growth
   else:m0=x[0];b0=growth
   w0=.13;w1=1/max(slopeprior**2,1.e-7);sx=m*(m-1)/2/s;sxx=(m-1)*m*(2*m-1)/6/s**2
   A=w0+m;B=sx;C=w1+sxx;D=A*C-B**2
   U=xs+w0*m0;V=xt+w1*b0;aa=(C*U-B*V)/D;bb=(A*V-B*U)/D
   SSE=max(.0001*scale**2,x2+w0*m0*m0+w1*b0*b0-U*aa-V*bb)
   postB=SSE+nu*scale**2
   lm=(math.lgamma((nu+m)/2)-math.lgamma(nu/2)+.5*(math.log(w0*w1/D)+nu*math.log(nu*scale**2)-(nu+m)*math.log(postB))) # common pi**(-n/2)
   mxs[j]=lp[j]+(logyes if j>0 else 0)+(m-1)*logno+lm
   if t==n:
    # damp short uncertain slope more strongly
    ses[j]=postB/(nu+m)*min(1.6,1+1./m)
    bf[j]=bb;inter[j]=aa+(m-1)/s*bb;nn[j]=m
  best=np.max(mxs[:t]);lp[t]=best+math.log(np.sum(np.exp(mxs[:t]-best)))
 w=np.exp(mxs-lp[n]);out=np.zeros((3,h))
 for k in range(h):
  U=u[k]
  for j in range(n):
   damp=.4+1.6/(1+nn[j]/s)
   for d in range(3):
    b=bf[j] if d>0 else 0.
    lam=damp if d==1 else 1.75 if d==2 else 1.
    b=b*(1-np.exp(-U*lam))/lam
    a=inter[j]+min(1.25,max(-1.25,b))-min(.7,ses[j])*(.85 if d!=2 else 1.15)
    out[d,k]+=w[j]*a
 return out
def change_set(y,s,h):
 z,t,idx,e=decomp(y,s);n=len(z);ss,fac,noise=seasonal(z,t,idx,e,s,4.)
 # permit a no-season hypothesis on weak repeated signals
 if n>=2*s:
  st0=ss*np.clip(1.4*fac-.12,0,1)
 else:st0=ss*.4
 x=z-st0[idx];x=x-x[0];sig=max(.001,np.median(abs(np.diff(x)))*1.05,np.median(abs(np.diff(x,2)))*.35)
 fi=(n+np.arange(h))%s;off=z[0]-st0[0]+st0[fi]
 out={}
 for slope in [0.,2.5,9.]:
  for hz in [1.2,4.]:
   res=_boc(x,s,h,sig,1/(hz*s),slope,0.)
   for k in ([0] if slope==0 else [1,2]):out['cp_%g_%g_%d'%(slope,hz,k)]=np.exp(off+res[k])
 return out
