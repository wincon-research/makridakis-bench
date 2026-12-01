import numpy as np
from numba import njit
from common import records,split
@njit(cache=True)
def matches(X,L,M,H,i):
 # Linear analog forecast using only observed histories; combine closeness on innovations and levels.
 n=L[i];m=M[i];h=H[i];q=X[i]
 # Match training windows and require enough paired measurements to distinguish smooth co-trends from pattern similarity
 W=min(60,n);nreq=min(18 if m==12 else 10 if m==4 else 9,n)
 nb=len(X);ds=np.ones((nb,h))*1e4;pr=np.zeros((nb,h));off=np.zeros((nb,h))-1
 if n<8:return ds,pr,off
 for k in range(nb):
  if M[k]!=m:continue
  b=X[k];nbt=L[k]
  for t in range(nreq,nbt):
   # self matches must precede the query, not include its unavailable future
   l=min(W,t)
   ma=0.;mb=0.;aa=0.;bb=0.;ab=0.;ada=0.;bdb=0.;adb=0.;da=0.;db=0.
   # using logs for proportional invariance
   for s in range(l):
    a1=q[n-l+s]-q[n-1];b1=b[t-l+s]-b[t-1];ma+=a1;mb+=b1;aa+=a1*a1;bb+=b1*b1;ab+=a1*b1
    if s>0:
     ua=q[n-l+s]-q[n-l+s-1];ub=b[t-l+s]-b[t-l+s-1];ada+=ua*ua;bdb+=ub*ub;adb+=ua*ub;da+=ua;db+=ub
   ma/=l;mb/=l;aa=aa/l-ma*ma;bb=bb/l-mb*mb;ab=ab/l-ma*mb
   ada=(ada-da*da/(l-1))/(l-1);bdb=(bdb-db*db/(l-1))/(l-1);adb=(adb-da*db/(l-1))/(l-1)
   if min(aa,bb,ada,bdb)<1e-12 or adb<=0. or ab<=0.:continue
   beta=ab/(bb+1e-16);bd=adb/(bdb+1e-16)
   rc=max(.00000000001,1-ab*ab/(aa*bb));rd=max(.00000000001,1-adb*adb/(ada*bdb))
   # Require match in innovations and close movement in levels not explained by coincidental smooth trends
   dist=np.sqrt(.48*rd+.36*min(2.,aa*rc/(ada+.02*aa))+.16*rc)
   dist*=1+2.5/max(1,l-4);dist*=1+.04*abs(np.log(max(.01,beta)))
   if dist>1.1:continue
   # use blend of constant proportional change and estimated elasticity; avoid accidental extremes
   beta=min(35.,max(.02,beta if dist<.06 else .8*beta+.2*min(2.0,max(.4,bd))))
   lev=(q[n-1]+ma)-beta*mb
   # local mismatch in recent history dwindles with horizon
   z=q[n-1]-lev
   for j in range(min(h,nbt-t)):
    # small penalty for very short context relative to prediction horizon
    d=dist*(1+.02*j/l)
    if d<ds[k,j]:
     ds[k,j]=d;pred=lev+beta*(b[t+j]-b[t-1])+z/(1.+.2*(j+1))
     pr[k,j]=min(q[n-1]+3,max(q[n-1]-3.,pred));off[k,j]=t
 return ds,pr,off
def matchpred(rs,fold=0,verbose=False):
 n=len(rs);ms=np.array([r['season_length'] for r in rs]);hs=np.array([r['horizon'] for r in rs]);ns=np.array([split(r,fold) for r in rs]);hsmax=max(hs)
 X=np.zeros((n,ns.max()))
 for i,r in enumerate(rs):X[i,:ns[i]]=np.log(np.maximum(r['y'][:ns[i]],1e-12))
 p=np.zeros((n,hsmax,4));mind=np.ones((n,hsmax));each=[]
 for i in range(n):
  ds,pr,off=matches(X,ns,ms,hs,i);ds=np.maximum(ds,1.e-5)
  mind[i,:hs[i]]=ds.min(0)
  for j in range(hs[i]):
   idx=np.argsort(ds[:,j])[:15]
   for k,(a,cut) in enumerate([(3,.1),(6,.07),(12,.035),(2,.24)]):
    w=np.power(cut+ds[idx,j],-a);ps=pr[idx,j];p[i,j,k]=np.sum(w*ps)/w.sum()
 return p,mind
if __name__=='__main__':
 from common import *
 import sys,time
 rs=records()
 for fold in map(int,sys.argv[1:]):
  st=time.time();p,dist=matchpred(rs,fold);np.savez('/tmp/exp/analog'+str(fold)+'.npz',p=p,d=dist)
  Y=test_arrays(rs,fold);print(fold,time.time()-st,'dist percentiles',np.percentile(dist[np.isfinite(Y)],[0,1,5,10,20,50,90,100]),flush=True)
  if fold==0:continue
  for lo,hi in zip([0,.001,.03,.1,.2,.35,.5,.65,.8],[.001,.03,.1,.2,.35,.5,.65,.8,3.]):
   mask=(dist>=lo)&(dist<hi)&np.isfinite(Y)
   if mask.sum():print(lo,mask.sum(),[round(np.mean(np.abs(np.exp(p[:,:,k][mask])/Y[mask]-1))*100,2) for k in range(4)],flush=True)
