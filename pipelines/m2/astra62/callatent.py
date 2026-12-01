import numpy as np
from season2 import calendar_grid
from local import decomp
from scipy.special import logsumexp
def cal_fit(y,s,h,offset):
 z,t,idx,e=decomp(y,s);n=len(y)
 # Difference of seasonally-centered high-frequency residuals, removing local shifts without blocking calendar.
 A=e.copy();A-=np.median(A)
 for k in range(s):
  mask=idx==k
  A[mask]-=np.mean(A[mask]) if np.any(mask) else 0.
 dn=np.diff(A);sig=max(.005,np.median(abs(dn-np.median(dn)))*.95)
 # remove high-surprise values for inference of weekday loadings
 A=np.clip(A,-2.8*sig,2.8*sig)
 B=calendar_grid(offset,n+h).copy().astype(float)
 for k in range(s):
  ii=idx==k
  if ii.any():B[:,np.arange(n+h)%s==k,:]-=np.mean(B[:,np.where(ii)[0],:],axis=1)[:,None,:]
 S=[];F=[];alpha=.35
 v=A[1:]-alpha*A[:-1];t=np.arange(len(v));w=2**((t-t[-1])/(8*s))
 for b in B:
  X=b[1:n]-alpha*b[:n-1];Z=b[n:];p0=np.array([.04]*5+[.018,.005])
  # 7 independent weekday coefficients, plus a "no trading days" hypothesis.
  for amp,pra in [(.0,.18),(.7,.43),(1.6,.29),(3.0,.10)]:
   prior=p0*amp;iv=1/(.010+.010*amp)**2
   D=(X.T*w)@X/sig**2+np.eye(7)*iv;bt=np.linalg.solve(D,(X.T*w)@v/sig**2+iv*prior)
   err=v-X@bt
   sc=-.5*(w@(err**2-v**2)/sig**2+iv*np.sum((bt-prior)**2)+np.linalg.slogdet(D/iv)[1])
   S.append(sc+np.log(pra));F.append(Z@bt)
 S=np.array(S).reshape(28,4);F=np.array(F).reshape(28,4,h)
 po=np.exp(S-logsumexp(S,axis=1)[:,None])
 return (po[:,:,None]*F).sum(1),np.clip(logsumexp(S,axis=1),-25,80)
def caljoint(rr,offsets=None):
 # Rows with common start and horizon. Temper pooled evidence to account for correlated observations across companies.
 R=[];E=[]
 for i,r in enumerate(rr):
  s=r['season_length'];y=r['y'];h=r['horizon'];off=(-(len(y)+h))%s if offsets is None else offsets[i]
  f,e=cal_fit(y,s,h,off);R.append(f);E.append(e)
 avg=np.mean(E,axis=0);ret=[]
 for f,e in zip(R,E):
  score=.68*e+.88*avg;w=np.exp(score-logsumexp(score));post=np.exp(np.clip(logsumexp(score)-np.log(len(w)),-15,15))
  ret.append(w@f*post/(post+.45))
 return ret
