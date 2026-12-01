import numpy as np
from scipy.special import logsumexp
from local import decomp
from season2 import smoothseason
from numba import njit
@njit(cache=True)
def harmfit(C,freq,s,sigma,pars):
 # Filter complex harmonic amplitude with a small common rotation between years.
 N,K,_=C.shape;L=len(pars);res=np.zeros((L,K,2,2));ll=np.zeros((L,K))
 for j in range(L):
  sv,q,rho,shift,pr=pars[j]
  for k in range(K):
   phi=2*np.pi*freq[k]*shift/s;cs=np.cos(phi)*rho;sn=np.sin(phi)*rho
   scalar=(freq[k]*2==s)
   if scalar:cs=rho;sn=0.
   rr=sv/(1.+.20*(freq[k]-1)**1.2);vv=rr;S=2.*sigma**2;ld=0.;dof=2
   a=0.;b=0.
   for t in range(N):
    e1=C[t,k,0]-a;e2=C[t,k,1]-b
    fv=1+vv
    S+=(e1**2+e2**2)/fv;dof+=1 if scalar else 2;ld+=(1 if scalar else 2)*np.log(fv);gain=vv/fv;a+=gain*e1;b+=gain*e2
    a,b=cs*a-sn*b,sn*a+cs*b
    vv=vv/fv*rho**2+q*(.45+min(2.,rr))
   ll[j,k]=-.5*(dof*np.log(S/dof)+ld)
   res[j,k,0,0]=a;res[j,k,0,1]=b
   res[j,k,1,0]=cs*a-sn*b;res[j,k,1,1]=sn*a+cs*b
 return res,ll
def harmseas(y,s,h):
 z,t,idx,e=decomp(y,s);n=len(y);N=min(18,n//s);u=np.arange(h);phase=u%s
 if N<2:
  v=smoothseason(y,s,h)['phase_mix'];return {'harm_ind':v,'harm_joint':v,'harm_rot':v}
 v=e[-N*s:].reshape(N,s).copy();v-=v.mean(1)[:,None];t=np.arange(s)+.5;ff=np.arange(1,s//2+1)
 F=np.stack([np.cos(2*np.pi*f*t/s)*np.sqrt(2/s) for f in ff],axis=1)
 G=np.stack([np.sin(2*np.pi*f*t/s)*np.sqrt(2/s) for f in ff],axis=1)
 F[:,-1]=(-1.)**np.arange(s)/np.sqrt(s);G[:,-1]=0.
 sigma=max(.005,np.median(abs(np.diff(v,axis=0)))*1.048)
 # winsorize a single annual outlier per month only if unsupported by repeated behavior
 med=np.median(v,axis=0);lims=np.maximum(3.3*sigma,np.median(abs(v-med),axis=0)*4.8);v=np.clip(v,med-lims,med+lims)
 C=np.stack([v@F,v@G],axis=2);pars=np.array([(sv,q,rho,shift,np.log(w*p0*p1)) for sv,w in [(.014,.21),(.30,.22),(1.3,.23),(6.,.22),(45.,.12)] for q,rho,p0 in [(.0001,1.,.40),(.05,1.,.23),(.30,.95,.19),(.85,.78,.18)] for shift,p1 in [(0.,.64),(.38,.18),(-.38,.18)]])
 result,L=harmfit(C,ff,s,sigma,pars);L-=L.max(0);out={}
 for name,pool,te in [('ind',.18,1.05),('joint',.74,1.1),('rot',.35,.72)]:
  P=(L+pool*np.mean(L,axis=1)[:,None])/te+pars[:,-1:];wp=np.exp(P-logsumexp(P,axis=0));c=np.sum(result*wp[:,:,None,None],axis=0)
  Y=c[:,:,0].T@F.T+c[:,:,1].T@G.T
  out['harm_'+name]=Y[np.minimum(u//s,1),phase]
 return out
