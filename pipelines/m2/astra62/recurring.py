import numpy as np
from scipy.special import gammaln,ndtr,logsumexp
from local import decomp,seasonal
from season2 import detrendp
def slog(x,nu,sc):
 return gammaln((nu+1)*.5)-gammaln(nu*.5)-.5*np.log(nu*np.pi)-np.log(sc)-.5*(nu+1)*np.log1p((x/sc)**2/nu)
def rare(y,s,h,base):
 z,t,idx,e=decomp(y,s);n=len(z);u=np.arange(1,h+1);phase=(n+u-1)%s;lv=detrendp(base,s,y)
 # smooth centered local level without a phase component. For the detection problem remove typical season only when estimating dispersion.
 ss,fac,sig=seasonal(z,t,idx,e,s,4)
 err=e-ss[idx]
 sig=max(.008, 1.48*np.median(abs(err-np.median(err))),sig*.82)
 # variance normalizer captures changes in volatility without using any outcome after the forecast origin.
 vol=np.array([max(.44*sig,.36*sig+1.48*.64*np.median(abs(err[max(0,j-s):min(n,j+s+1)]))) for j in range(n)])
 targ=np.median(vol[-s:])
 out=np.empty((3,h))
 for k in range(s):
  kk=phase==k
  if not np.any(kk):continue
  ee=e[idx==k];sigma=vol[idx==k];N=len(ee);trend=z[idx==k]-ee
  if N<2:
   out[:,kk]=np.log(base)[kk];continue
  # Unexplained calendar deviations are expected to be heavy tailed. Compare a persistent, tighter phase-specific process to those ordinary shocks.
  null=slog(ee,4,sigma*.95);logps=[np.log(.60)];mus=[0.];sds=[targ];muabs=[False]
  for j in range(N-1):
   J=N-j;xs=ee[j:];ww=1/sigma[j:]**2;eff=ww/ww.mean();t=(np.arange(J)-J+1)
   ww=eff;ps=.40*(.44 if j==0 else .56/max(1,N-2))
   for dyn,pd in [(False,.62),(True,.38)]:
    # NIG integration. Magnitudes at consecutive recurrences can form a clear regime even when occasional one-off spikes elsewhere are large.
    A=np.stack([np.ones(J),t if dyn else np.zeros(J)],1)
    cov0=np.diag([4.5, .45]);G=np.linalg.inv(cov0);D=(A.T*ww)@A+G;Di=np.linalg.inv(D)
    for ab,pa in [(False,.78),(True,.22)]:
     v=xs if not ab else z[idx==k][j:]-trend[-1];b=Di@((A.T*ww)@v)
     s20=np.median(sigma[j:])**2;nu0=.95
     rss=np.sum(ww*(v-A@b)**2)+b@G@b+nu0*s20
     # With a common base scale, sum(ww)=number of observations
     sig2=rss/(J+nu0)
     lm=(gammaln((J+nu0)/2)-gammaln(nu0/2)+.5*nu0*np.log(nu0*s20)-.5*(J+nu0)*np.log(rss)-.5*J*np.log(np.pi)-.5*np.linalg.slogdet(D@cov0)[1]+.5*sum(np.log(ww)))
     xp=np.array([1,.72 if dyn else 0.]);m=b@xp
     vpred=sig2*(1+xp@Di@xp)
     logps.append(np.log(ps*pd*pa)+lm-sum(null[j:]));mus.append(m+(trend[-1] if ab else 0.));sds.append(np.sqrt(vpred));muabs.append(ab)
  M=np.array(mus);S=np.minimum(.95,np.array(sds));ab=np.array(muabs)
  for iq,fidx in enumerate(np.where(kk)[0]):
   old=np.log(base[fidx]);level=lv[fidx];mu=np.where(ab,M-level,M);p0=old-level
   for q,(temp,risk) in enumerate([(1.,.60),(1.55,.8),(.74,.48)]):
    logs=np.array(logps)/temp;prob=np.exp(logs-logsumexp(logs))
    # Only replace phase estimate when there is substantial evidence for a repeating anomaly. Otherwise preserve the outside forecast.
    strong=((abs(mu)>.85*targ)&(np.arange(len(mu))>0));power=np.sum(prob*strong);conf=np.clip((power-.22)/.68,0,1)
    mu0=mu.copy();mu0[0]=p0+risk*S[0]**2
    pr=prob*np.exp(-risk*mu0+.5*(risk*S)**2);pr/=pr.sum();c=mu0-risk*S**2
    lo=np.min(c-3*S);hi=np.max(c+3*S)
    for _ in range(18):
     center=(lo+hi)/2
     if pr@ndtr((center-c)/S)<.5:lo=center
     else:hi=center
    out[q,fidx]=old+conf*np.clip((lo+hi)*.5-p0,-1.6,2.05)
 return {k:np.exp(v) for k,v in zip(['rare_best','rare_caut','rare_dyn'],out)}
