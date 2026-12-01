import numpy as np
from local import local_set,robust_line,seasonal,decomp
from changepoint import change_set
from structural import fitss
from strategy import wmix
def ratio_methods(y,s,h):
 n=len(y);u=np.arange(1,h+1);fi=(n+u-1)%s
 if n<s+2:
  return {k:np.full(h,np.median(y[-3:])) for k in ['flat','local','growth','ss','adapt','curve']}
 z,t,idx,e=decomp(y,s);ss,f,sd=seasonal(z,t,idx,e,s,3.)
 x=z-ss[idx];tt=(t-n+1)/s;U=u/s
 S=[robust_line(tt,x,2**(tt/hl)) for hl in [.25,.65,1.7,6.]]
 a,b=S[0];aa,bb=S[1];a3,b3=S[2];a4,b4=S[3]
 b0=bb*.35+b3*.65
 # extrapolate ratios with optional saturation (useful for product adoption) and damp uncertain slopes
 accel=(b-b3)*np.sign(b3);dec=np.clip(-accel/(abs(b3)+.07),0,2)
 at=.5*a+.35*aa+.15*np.average(x-b0*tt,weights=2**(tt/.22))
 slope=np.clip(.35*b+.50*bb+.15*b3,-1.4,1.4)
 def fx(a,ext):return np.exp(ss[fi]+a+np.clip(ext,-1.1,1.1)-sd**2*.65)
 out={'flat':fx(np.average(x,weights=2**(tt/.3)),0.),'growth':fx(at,(.5*b0+.5*b4)*(1-np.exp(-.45*U))/.45),'local':fx(at,slope*(1-np.exp(-U*.85))/.85),'curve':fx(at,slope*(1-np.exp(-(dec*1.5+.6)*U))/(dec*1.5+.6))}
 ss=fitss(y,s,h,families=('log',),reduce=True)[0]['ss_log_2_0.75'];cp=change_set(y,s,h)['cp_2.5_1.2_2']
 out['ss']=ss;out['adapt']=cp**.45*ss**.55
 return out
def references(rows,r):
 g=r['sector'];d=r['descr'];mys=r['series_id'];s=r['season_length'];h=r['horizon']
 if g=='automotive':
  cand=['Industry retail deliveries','Company retail deliveries','Division retail deliveries']
 elif g=='pharmaceutical':
  cand=['Product-group sales','Commodity 33333 sales'] if not d.startswith('Industry') else ['Industry new prescriptions','Industry prescription refills']
 elif g=='controls':
  cand=['Industry furnace shipments','Fan and limit market unit sales','Residential division revenue']
 elif g=='paper':
  cand=[a['descr'] for a in rows if a['sector']==g and a['horizon']==h and a['series_id']!=mys]
 else:cand=[]
 return [a for name in cand for a in rows if a['descr']==name and a['series_id']!=mys and h==a['horizon'] and s==a['season_length']]
def calc_hier(y,z,s,h,base,group):
 n=min(len(y),len(z));y=y[-n:];z=z[-n:];out={}
 dx=np.diff(np.log(z));dy=np.diff(np.log(y));beta=np.cov(dx,dy)[0,1]/(dx.var()+1e-9) if n>3 else 1.
 be=np.clip(beta,.0,2.0)*.75+.25 # positive demand
 for label,b in [('one',1.),('beta',be)]:
  sc=np.mean(z);v=y/(z/sc)**b;ds=ratio_methods(v,s,h)
  for k,p in ds.items():out[label+'_'+k]=p*(base/sc)**b
 return out
def summarize_hier(ps,g):
 roles={'pharmaceutical':[.70,.30],'automotive':[.45,.25,.30],'controls':[.30,.40,.30]}.get(g,[1]*len(ps))
 roles=np.array([roles[min(i,len(roles)-1)] for i in range(len(ps))]);roles=roles/roles.sum()
 return {k:np.exp(sum(np.log(q[k])*v for q,v in zip(ps,roles))) for k in ps[0]}
