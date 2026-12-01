import numpy as np
from scipy.special import logsumexp
from local import decomp
from season2 import smoothseason,detrendp
def seasonal_gp(y,s,h):
 z,t,idx,e=decomp(y,s);n=len(y);nr=min(13,n//s);u=np.arange(h);fut=u%s
 if nr<2:
  a=smoothseason(y,s,h)['phase_mix']
  return {'gp_station':a,'gp_changing':a,'gp_sparse':a,'gp_fast':a}
 v=e[-nr*s:].reshape(nr,s).copy();v-=v.mean(1)[:,None];a=np.arange(nr)
 # scale measured after differencing at the same phase; smooth differences get a smaller penalty for trend.
 dy=np.diff(v,axis=0);sig=max(.003,np.median(abs(dy-np.median(dy)))*1.02)
 # cap isolated anomalous orders, while protecting shifts that repeat at a phase
 m=np.median(v,axis=0);spread=np.median(abs(v-m),axis=0)*1.48;lim=2.8*np.maximum(spread,sig*.9)
 v=np.clip(v,m-lim,m+lim)
 # prior on variance (3 df); marginal posterior variances by phase
 scale2=np.maximum(sig*.3,.68*sig+.32*np.mean(abs(dy),axis=0)*.87)**2
 Y=v/np.sqrt(scale2)
 nr=len(Y);yp=[];var=[];ll=[];pr=[];typ=[]
 A=np.arange(nr+2);const=np.ones((nr+2,nr+2));dist=abs(A[:,None]-A);last=nr-1
 for strength,ps in [(.012,.18),(.28,.20),(1.1,.24),(3.3,.22),(12.,.16)]:
  shapes=[('stat',const, .26)]
  trend=(A-A[:nr].mean())/max(2,nr/2)
  trend[nr:]=trend[nr-1]+(trend[nr-1]-trend[nr-2])*np.array([.75,1.15])
  for q,p in [(.35,.12),(1.75,.13),(6.,.035)]:
   shapes.append(('change',const+q*np.outer(trend,trend),p))
  for j in range(1,nr):
   f=(A>=j).astype(float)
   shapes.append(('change',const+.85*np.outer(f,f),.14/(nr-1)))
   f=np.clip((A-j+.3)/2.4,0,1.8);shapes.append(('change',const+np.outer(f,f),.125/(nr-1)))
  for q,tau in [(.5,2.),(2.,2.5)]:
   shapes.append(('rw',const+q*np.exp(-dist/tau),.095))
  for typ0,Q,p0 in shapes:
   Q=strength*Q;M=Q[:nr,:nr]+np.eye(nr)
   Mi=np.linalg.inv(M);tg=Q[nr:,:nr]@Mi;yp.append(tg@Y)
   se=(Y*(Mi@Y)).sum(0);v2=(se+3.0)/(nr+3.)
   var.append(scale2[None,:]*v2[None,:]*((1+np.diag(Q)[nr:]-np.sum(tg*Q[nr:,:nr],axis=1))[:,None]))
   ll.append(-.5*np.linalg.slogdet(M)[1]-.5*(nr+3)*np.log(v2));pr.append(np.log(ps*p0));typ.append(typ0)
 ll=np.array(ll);pr=np.array(pr);yp=np.array(yp)*np.sqrt(scale2)[None,None,:];var=np.array(var);typ=np.array(typ)
 result={}
 for name,tau,local,force in [('station',1.2,.9,'stat'),('changing',2.,.6,'all'),('sparse',1.7,1.6,'all'),('fast',2.,1.15,'change')]:
  # sharing preference for temporal kernels across phases, with spike/slab deviations by phase.
  logp=(ll-ll.max(0))
  J=(logp.mean(1)*min(4,np.sqrt(s))/tau+pr)[:,None]+logp*local
  if force!='all':J[typ!=force]=-1e4
  w=np.exp(J-logsumexp(J,axis=0));q=(yp*w[:,None]).sum(0)
  vq=np.sum((var+(yp-q)**2)*w[:,None],axis=0);q-=.60*np.minimum(.5,vq)-.60*np.mean(np.minimum(.5,vq),axis=1,keepdims=True);q-=q.mean(1)[:,None]
  result['gp_'+name]=q[np.minimum(u//s,1),fut]
 return result
