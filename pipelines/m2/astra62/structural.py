import numpy as np
from numba import njit
from itertools import product
@njit(cache=True)
def kalman(z,s,h,params,cuts,sig0):
    n=len(z);Q=len(params);M=len(cuts);D=s+2
    logs=np.empty((M,Q));means=np.zeros((M,Q,h));vpred=np.zeros((M,Q,h));sigt=np.zeros((M,Q))
    # use exact Gaussian conjugate scale for score, mild robustification of extreme innovations
    for j in range(Q):
      qL,qB,phi,sv,qs,initialB,prior=params[j];x=np.zeros(D);x[0]=z[0]
      V=np.zeros((D,D));V[0,0]=10.;V[1,1]=initialB/s**2
      for k in range(s):
       for l in range(s):V[2+k,2+l]=sv*((1. if l==k else 0.)-1./s)
      SSE=sig0**2;ldet=0.;count=1.;m=0;vp=np.zeros(D);tw=np.zeros(D);locSSE=.0;cn=.0
      for t in range(n):
        k=t%s+2
        # predict new state via sparse transition
        if t>0:
            x[0]+=x[1];x[1]*=phi
            V[0,0]+=2*V[1,0]+V[1,1]+qL
            V[1,0]=(V[1,0]+V[1,1])*phi;V[0,1]=V[1,0]
            V[1,1]=V[1,1]*phi**2+qB/(s*s)
            for l in range(2,D):
                V[0,l]+=V[1,l];V[l,0]=V[0,l];V[1,l]*=phi;V[l,1]=V[1,l]
            V[k,k]+=qs
        err=z[t]-x[0]-x[k]
        for l in range(D):vp[l]=V[l,0]+V[l,k]
        f=1+vp[0]+vp[k]
        sq=err*err/f
        ratio=sq/max(1e-14,SSE/count)
        eff=1.
        if t>s and ratio>12.25:eff=min(30.,(ratio/12.25)**.7)
        if t>0:
            SSE+=sq*(1/eff);ldet+=np.log(f)+(eff-1)*.65
            count+=1.
            locSSE=locSSE*.92+sq*(1/eff);cn=cn*.92+1.
        f=f+eff-1.
        for l in range(D):
            tw[l]=vp[l]/f;x[l]+=tw[l]*err
        for l in range(D):
            for a in range(D):V[l,a]-=tw[l]*vp[a]
        if m<M and t+1==cuts[m]:
            sigma2=SSE/count;local2=locSSE/max(.001,cn)
            logs[m,j]=-.5*(count*np.log(max(1e-14,sigma2))+ldet)+prior
            sigt[m,j]=sigma2
            fb=0.;lvq=0.;bq=0.
            for u in range(1,h+1):
                kk=(t+u)%s+2;fb+=phi**(u-1)
                means[m,j,u-1]=x[0]+fb*x[1]+x[kk]
                vv=1+V[0,0]+V[kk,kk]+fb**2*V[1,1]+2*(V[0,kk]+fb*(V[0,1]+V[1,kk]))+qL*u+qs*((u-1)//s+1)+bq
                vpred[m,j,u-1]=max(.0,vv)*(.7*sigma2+.3*local2)
                bq+=qB/s**2*fb**2
            m+=1
    return logs,means,vpred,sigt
def fitss(y,s,h,cuts=None,families=('log','raw'),reduce=False):
 cuts=[len(y)] if cuts is None else sorted(cuts);outs=[{} for c in cuts]
 pp=[]
 for qL in [0.0003,.04,.45,4.,30.]:
  for qB,halfb,initB in [(0,10,0), (0,1e5,6),(.015,3,6),(.35,1.5,6),(3.,1.2,6),(.70,1e5,6)]:
   for sv,qs in [(.001,.0002),(.25,.008),(1.4,.015),(12.,.025),(12.,.35)]:
    prior= -.35*np.log1p(qL)-.15*np.log1p(qB)-.03*np.log1p(sv)
    pp.append([qL,qB,2**(-1/(halfb*s)),sv,qs,initB,prior])
 params=np.array(pp)
 for tr in families:
  scale=y[:min(5,len(y))].mean()
  z=np.log(y/scale) if tr=='log' else y/scale-1.
  sig0=max(.00001, np.median(np.abs(np.diff(z[:min(s+1,min(cuts))])))*.7)
  L,M,V,S=kalman(z,s,h,params,np.array(cuts),sig0)
  for im,c in enumerate(cuts):
    for tem in ([2.] if reduce else [1.,2.,4.]):
     a=L[im];w=np.exp((a-a.max())/tem);w/=w.sum();center=w@M[im]
     vv=w@(M[im]-center)**2
     var=w@V[im];lim=np.clip(np.max(np.abs(z[:c]-z[c-1])),.25,2.1);center=np.clip(center,z[c-1]-lim,z[c-1]+lim)
     adjust=np.minimum(.45,np.minimum(var,w@S[im]*2.75+vv)+.65*vv)
     if tr=='raw':
      last=y[c-1]/scale
      pred=scale*np.maximum(center+1,.25*last);adj=np.minimum(.3,adjust/np.maximum((1+center)**2,.0001))
     else:
      pred=scale*np.exp(center);adj=adjust
     for bias in ([.75] if reduce else [0.,.75,1.15]):
      outs[im]['ss_%s_%g_%g'%(tr,tem,bias)]=pred*np.exp(-bias*adj)
 return outs
