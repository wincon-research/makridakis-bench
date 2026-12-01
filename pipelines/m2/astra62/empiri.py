import numpy as np
from local import decomp,seasonal,robust_line
def weightedq(x,w):
 o=np.argsort(x);x=x[o];w=w[o];q=w.cumsum()-.5*w
 return np.interp(.5*w.sum(),q,x)
def emp_set(y,s,h):
 z,t,idx,e=decomp(y,s);n=len(z);u=np.arange(1,h+1);fi=(n+u-1)%s;tt=(t-n+1)/s
 ss,fac,noise=seasonal(z,t,idx,e,s,3.)
 x=z-ss[idx];mad=lambda v:np.median(abs(v-np.median(v)))+.0001
 b=np.median(x[s:]-x[:-s]) if n>s else 0;b=np.clip(b,-1.25,1.25)
 recent=x[-min(s,n):]
 # detect a new, sustained low-volatility level versus unstable older orders
 if n>=2*s:
    cc=max(4,round(.70*s));m=max(.0005,np.std(np.diff(x[-cc:])));old=max(.0005,np.std(np.diff(x[:-cc])))
    ratio=min(1.,(m/(old+.0003))**1.5)
 else:ratio=1.
 out={}
 for trend,bt in [('flat',0.),('damp',b*.65)]:
  xx=x-bt*tt
  for hl in [.35,1.25,4.5]:
   ww=2**(tt/(hl*np.clip(ratio*2.0,.18,1.)));ww/=ww.sum()
   # direct empirical MAPE center of detrended log observations
   w=ww*np.exp(np.clip(np.median(xx)-xx,-3,3))
   a=weightedq(xx,w)
   # repeatable phase-specific offsets with support-size shrinkage
   q=[];K=s*(.5+fac*.8)
   for k in range(s):q.append(weightedq(xx,w*(1.+K*(idx==k))))
   qq=np.array(q);sh=1. if n>=2*s else .5;phq=a+.60*(qq-a)*sh
   tr=bt*(1-np.exp(-u/s))/(1.)
   out['emp_%s_%g'%(trend,hl)]=np.exp(phq[fi]+ss[fi]+tr)
   if trend=='flat':out['emp_nosea_%g'%hl]=np.full(h,np.exp(weightedq(z,ww*np.exp(np.clip(np.median(z)-z,-3,3)))))
 return out
