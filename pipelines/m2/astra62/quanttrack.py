import numpy as np
from local import decomp,seasonal
from season2 import detrendp
def qfit(tt,z,weights,sl0,reg,sc):
 n=len(z);A=np.stack([np.ones(n),tt],1);ww=weights/weights.max()
 beta=np.array([np.average(z-tt*sl0,weights=ww),sl0])
 for j in range(15):
  res=z-A@beta
  # downweight extremely low measurements in determination of the slope; relative median sets level separately
  w=ww/np.sqrt(res**2+(.11*sc)**2)*np.exp(np.clip(-.50*res,-.8,.8))
  iv=reg/(.09+2.*sc)
  bn=np.linalg.solve((A.T*w)@A+np.diag([1e-9,iv]),(A.T*w)@z+np.array([0,iv*sl0]));b=.1*beta+.9*bn
  if np.max(abs(b-beta))<.0001:break
  beta=b
 return beta
def wq(x,w):
 i=np.argsort(x);a=x[i];cs=(np.cumsum(w[i])-.5*w[i])/w.sum();return np.interp(.5,cs,a)
def quant_set(y,s,h,base):
 z,t,idx,e=decomp(y,s);ss,fac,sd=seasonal(z,t,idx,e,s,3.);x=z-ss[idx];sd=max(.008,sd)
 tt=(t-np.max(t))/s;u=np.arange(1,h+1)/s
 if len(x)>s:g0=np.median(x[s:]-x[:-s])
 else:g0=0.
 g0=np.clip(g0,-1.,1.);out={}
 ph=np.log(base)-detrendp(base,s,y)
 for hl in [.45,1.,2.6]:
  w=2**(tt/hl);sig=sd
  for shrink in ['flat','slow','grow']:
   prior=0. if shrink=='flat' else g0*(.3 if shrink=='slow' else .85)
   a,b=qfit(tt,x,w,prior,5. if shrink=='flat' else 2.,sig);b=np.clip(b,-1.24,1.24)
   if shrink=='flat':b*=.28
   if shrink=='slow':b*=.70
   target=x-b*tt
   lm=np.average(target,weights=w);rw=w*np.exp(np.clip(lm-target,-2.5,2.5))
   level=wq(target,rw);level=.85*level+.15*a
   # uncertainty in slope accumulation grows at longer horizons; signal saturation for large directional trends
   dmp=1.5 if shrink=='flat' else (.9 if shrink=='slow' else .36)
   out['quant_%g_%s'%(hl,shrink)]=np.exp(level+b*(-np.expm1(-dmp*u))/dmp+ph)
 return out
