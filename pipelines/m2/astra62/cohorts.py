import numpy as np
from local import robust_line,seasonal,decomp
def cohort_set(y,s,h):
 z,t,idx,e=decomp(y,s);n=len(y);u=np.arange(1,h+1);fi=(n+u-1)%s;ss,fac,noise=seasonal(z,t,idx,e,s,4)
 tz=(t-n+1)/s;Tf=u/s
 # long and short rolling center slopes in deseasonalized units
 x=z-ss[idx];out={}
 a,b=robust_line(tz,x,2**(tz/1.7));a0,b0=robust_line(tz,x,2**(tz/.6));a3,b3=robust_line(tz,x,2**(tz/6))
 # estimates of global trend curvature from serial halves
 noise=max(.001,noise); ww=(.5**((-tz)/1.5));b_old=b3
 for mode in ['flat','linear','damp','decel']:
  if mode=='flat':bg=.0;extend=Tf*0
  elif mode=='linear':bg=(b0*.25+b*.5+b3*.25);extend=bg*Tf
  elif mode=='damp':bg=b*.55+b0*.35+b3*.10;extend=bg*(1-np.exp(-.70*Tf))/.70
  else:
   bg=b*.52+b0*.42+b3*.06
   # shrink persistence in rates of change when exponentially decelerating; additive rate mixed
   relax=np.clip((b3-bg)*np.sign(bg)/(abs(bg)+.06),0,1)
   gamma=.27+1.35*relax;extend=bg*(1-np.exp(-gamma*Tf))/gamma
  bg=np.clip(bg,-1.5,1.5);extend=np.clip(extend,-1.5,1.5)
  for half in [1.25,3.,9.]:
   w=2**(tz/half);res=z-bg*tz
   lr=np.average(res-ss[idx],weights=w)
   mu=np.zeros(s);bs=np.zeros(s);scale=np.zeros(s);wt=np.zeros(s);last=np.zeros(s)
   for j in range(s):
    mask=idx==j;ifail=not np.any(mask)
    if ifail:mu[j]=lr;scale[j]=noise;continue
    v=res[mask];tt=tz[mask];ws=w[mask];wt[j]=(ws.sum()**2/(ws@ws));aa,bb=robust_line(tt,v,ws,1)
    mv=np.average(v,weights=ws)
    last[j]=v[-1];mu[j]=mv;bs[j]=bb;scale[j]=np.sqrt(np.average(np.minimum((v-mv)**2,(3.4*noise)**2),weights=ws))
   # estimated cohort slopes -> shrink to prevent trend on noise
   mbs=np.mean(bs);bs-=mbs
   effective=max(1.1,min(n/s,3.5*half));sig_slope=noise**2*12/(effective**3-effective+1)
   rel=np.clip(1-sig_slope/(np.mean(bs**2)+1e-8),.0,.90)
   slope=np.clip(bs*rel,-1.2,1.2)
   # posterior shrink seasonal levels to no season when weak; overall recent level carried via x
   mu=(mu-mu.mean())*(fac**.65)+np.average(res-ss[idx],weights=2**(tz/(.45 if mode!='flat' else .78)))
   lag=np.array([np.average(tz[idx==j],weights=w[idx==j]) if np.any(idx==j) else 0 for j in range(s)])
   drift=(np.minimum(2.25,-lag[fi])+.80*Tf)*slope[fi]
   adj=.65*(scale**2*wt+noise**2*3)/(wt+3)
   for f in [0.,.8]:
    out['co_%s_%g_%g'%(mode,half,f)]=np.exp(mu[fi]+extend+drift*f-np.minimum(.65,adj[fi]))
 return out
