import numpy as np
from season2 import detrendp
from local import decomp,seasonal
def slowing(y,s,h,base):
 n=len(y)
 if n<2*s+s//2:return base
 # An intermittent plateau is more plausible after repeated directional growth than in a stationary, high-variance orders process.
 z,t,idx,e=decomp(y,s);ss,f,sd=seasonal(z,t,idx,e,s,3.);x=z-ss[idx];tt=(t-n+1)/s
 yoy=x[s:]-x[:-s];prev=yoy[:-s]
 if len(prev)<s//2:return base
 w=2**(np.arange(1-len(prev),1)/s/2);g0=np.average(np.clip(prev,np.quantile(prev,.12),np.quantile(prev,.88)),weights=w)
 ys=yoy[-s:];g1=np.median(ys)*.58+np.log(y[-s:].mean()/y[-2*s:-s].mean())*.42;gr=np.sign(g0)
 amp=np.abs(g0);delta=(g0-g1)*gr
 conf=np.clip((amp-.045)/(sd*.50+.12),0,1)*np.clip((delta-.065)/(.45*amp+.07),0,1)
 # noisy single-period reversals should not dictate the long horizon.
 consistency=np.mean(np.sign(prev)==gr)
 gain=.62*conf*np.clip((consistency-.50)/.40,0.,1.)*np.clip(1-(abs(g1)/(.12+amp))*.45,0,1.)
 if gain<.001:return base
 slope=np.clip(.48*g1,-.52,.65)
 lev=np.average(x-tt*slope,weights=2**(tt/.34));u=np.arange(1,h+1)/s
 target=lev+slope*(-np.expm1(-u))-.66*min(.5,sd**2)
 return base*np.exp(gain*np.clip(target-detrendp(base,s,y),-.64,.64))
def slowing2(r,p):
 y=r['y'];s=r['season_length'];h=r['horizon'];n=len(y);g=r['sector']
 if g not in ('pharmaceutical','automotive','controls') or n<3*s:return p
 # Require the deceleration signal to have been visible across sub-periods before moving a budget projection.
 z=np.log(y);dy=z[s:]-z[:-s];a=np.median(dy[:-s]);r1=np.median(dy[-s:-s//2]);r2=np.median(dy[-s//2:]);sign=np.sign(a)
 strength=min((a-r1)*sign,(a-r2)*sign)
 w=np.clip(strength/(.12+.3*abs(a)),0.,1.)*.76
 if g=='pharmaceutical' and n>=4*s:
  b=np.median(dy[-2*s:-s]);c=np.median(dy[-3*s:-2*s])
  # persistent taper, as distinct from one recent shock
  w*=.35+.65*np.clip(((c-b)*sign+.035)/(.10+.1*abs(a)),0.,1.)
 return p*(slowing(y,s,h,p)/p)**w
