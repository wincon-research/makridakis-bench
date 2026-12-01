import numpy as np
from numba import njit
from experts import localpred,seasonal
from common import split
@njit(cache=True)
def alignments(X,Z,ns,ms,cs,i):
 # shrink correlations, especially for short free-lag alignments.
 n=ns[i];m=ms[i];out=np.zeros((len(ns),5));q=X[i];u=Z[i]
 for k in range(len(ns)):
  if ms[k]!=m or k==i:continue
  nz=ns[k];x=X[k];v=Z[k]
  lmin=min(28,max(10,int(max(n,nz)*.23)));best=0.
  for of in range(max(-n+lmin,-55),min(nz-lmin,65)+1):
   # query time t corresponds to peer t+of
   a=max(0,-of);b=min(n,nz-of);l=b-a
   if l<lmin or b<n-min(4,m):continue
   # Cauchy prior on start-offset and distance to peer's origin
   prior=.7+(.16 if of==0 else 0)+(.08 if of==nz-n else 0)+(.08 if cs[i]==cs[k] else 0)
   if of%m==0:prior+=.035
   # contemporaneous shocks: use multi-scale differences and seasonally adjusted levels
   uu=0.;vv=0.;uv=0.;u2=0.;v2=0.;uv2=0.;du=0.;dv=0.;lx=0.;ly=0.;lx2=0.;ly2=0.;lxy=0.
   for t in range(a,b):
    ux=u[t]-u[a];vx=v[t+of]-v[a+of]
    lx+=ux;ly+=vx;lx2+=ux*ux;ly2+=vx*vx;lxy+=ux*vx
    if t>a:
     ux=u[t]-u[t-1];vx=v[t+of]-v[t+of-1]
     uu+=ux*ux;vv+=vx*vx;uv+=ux*vx;du+=ux;dv+=vx
    if t>=a+3:
     ux=u[t]-u[t-3];vx=v[t+of]-v[t+of-3];u2+=ux*ux;v2+=vx*vx;uv2+=ux*vx
   uu-=du*du/(l-1);vv-=dv*dv/(l-1);uv-=du*dv/(l-1)
   lx2-=lx*lx/l;ly2-=ly*ly/l;lxy-=lx*ly/l
   rd=uv/np.sqrt(max(1e-12,uu*vv));r3=uv2/np.sqrt(max(1e-12,u2*v2));rl=lxy/np.sqrt(max(1e-12,lx2*ly2))
   # confidence on actual relationship not just trend
   re=max(.0,min(rd,r3+.15))
   eff=prior*(.56*re+.33*r3+.11*rl)-.75/np.sqrt(l-3)
   if re>.9 and rl>.95:eff+=.20*(re-.9)*10
   if eff>best:
    best=eff
    beta=(.5*uv/max(vv,1e-14)+.3*uv2/max(v2,1e-14)+.2*lxy/max(ly2,1e-14))
    out[k]=np.array((eff,of,beta,rd,rl))
 return out
def factor(rs,p,fold=0):
 # regress log levels on correlated panels in overlapping histories, then forecast the residual independently
 ns=np.array([split(r,fold) for r in rs]);ms=np.array([r['season_length'] for r in rs]);cs=np.array([r['category'] for r in rs]);cs=np.unique(cs,return_inverse=True)[1]
 X=np.zeros((len(rs),ns.max()));Z=X.copy();S=X.copy()
 for k,r in enumerate(rs):
  n=ns[k];x=np.log(np.maximum(r['y'][:n],1.e-12));X[k,:n]=x;m=ms[k];s=seasonal(x,m)[0];Z[k,:n]=x-s[np.arange(n)%m];S[k,:m]=s
 R=np.zeros((*p.shape,3));cf=np.zeros(len(rs));dm=np.zeros(len(rs))
 for i,r in enumerate(rs):
  aa=alignments(X,Z,ns,ms,cs,i);idx=np.argsort(-aa[:,0])[:6];n=ns[i];h=r['horizon'];m=ms[i]
  candidates=[];w=[];cf[i]=aa[idx[0],0]
  for k in idx:
   sim,of,beta,rd,rl=aa[k];of=int(of);nz=ns[k]
   if sim<.28 or beta<.001:continue
   t0=max(0,-of);end=n+of;beta=np.clip(beta,.02,30.)
   # extended peer predictor (log median, short-term pad), compressed toward a safely related range
   xp=np.concatenate([X[k,:nz],p[k,:h],p[k,h-1]*np.ones(h)])
   if end+h>len(xp):continue
   xf=xp[t0+of:end+h];yh=X[i,t0:n];b0=n-t0
   # season of target is not necessarily same seasonal pattern as covariate; forecast residual
   res=yh-beta*xf[:b0];cent=res.mean();res=np.clip(res-cent,-10,10)
   pr=localpred(np.exp(res),m,h)
   # stable res forecast with limited trends: no need extrapolate trend incompatible with common factor
   rp=np.median(pr[:,[0,1,2,4,11,13,14,25,27,35,37]],axis=1)
   pp=rp+cent+beta*xf[b0:]
   # second version detrended/seasonally adjusted deviations transfer
   cov=Z[k,max(0,min(end,nz)-6):min(end,nz)].mean()
   zq=Z[i,max(0,n-6):n].mean()
   d2=zq+S[i,(n+np.arange(h))%m]+beta*(xf[b0:]-S[k,(end+np.arange(h))%m]-cov)
   candidates.append([pp,d2]);w.append(sim)
  if w:
   w=np.array(w)
   preds=np.array(candidates)
   wt=np.exp(15*(w-w.max()));wt/=wt.sum();R[i,:h,0]=(preds[:,0,:]*wt[:,None]).sum(0);R[i,:h,1]=(preds[:,1,:]*wt[:,None]).sum(0);R[i,:h,2]=preds[0,0]
  else:R[i,:h,:]=p[i,:h,None]
 return R,cf
if __name__=='__main__':
 from common import *
 from val import ens,witha
 for fold in (1,2):
  rs=records();p=ens(fold);Y=test_arrays(rs,fold);v,cf=factor(rs,p,fold);np.savez(f'/tmp/exp/fac{fold}.npz',v=v,cf=cf);print('cf',np.percentile(cf,[1,10,25,50,75,90,95,100]))
  for l,r in zip([0,.3,.45,.55,.65,.8],[.3,.45,.55,.65,.8,2.]):
   ok=(cf>l)&(cf<=r);print('cf group',l,ok.sum(),[np.round(np.nanmean(abs(np.exp((1-b)*p[ok]+b*v[ok,:,0])/Y[ok]-1))*100,2) for b in [0,.25,.5,.8,1.]])
