import numpy as np
from common import *
from experts import seasonal,localpred
from factor import alignments
def multi(rs,p,fold=0):
 ns=np.array([split(r,fold) for r in rs]);ms=np.array([r['season_length'] for r in rs]);cs=np.array([cat(r) for r in rs])
 X=np.zeros((len(rs),max(ns)));Z=X.copy();Se=X.copy()
 for i,r in enumerate(rs):
  n=ns[i];m=ms[i];x=np.log(np.maximum(r['y'][:n],1.e-12));X[i,:n]=x;s=seasonal(x,m)[0];Z[i,:n]=x-s[np.arange(n)%m];Se[i,:m]=s
 out=np.zeros((*p.shape,2));conf=np.zeros((len(rs),2))
 for i,r in enumerate(rs):
  sm=alignments(X,Z,ns,ms,cs,i);idx=np.argsort(-sm[:,0])[:16];sim=sm[idx,0];h=r['horizon'];m=ms[i];n=ns[i]
  out[i,:h,:]=p[i,:h,None];conf[i,0]=sim[0]
  if sim[0]<.43:continue
  keep=(sim>max(.37,sim[0]-.27))&(sm[idx,2]>.02)&(sm[idx,1]>-n*.45);idx=idx[keep][:9];sim=sm[idx,0]
  if len(idx)<2:continue
  K=len(idx);a=max(0,int(-sm[idx,1].min()));l=n-a;Y=X[i,a:n];V=Z[i,a:n];cols=[];cols0=[];sims=[];dm=[]
  if l<10:continue
  for k,si in zip(idx,sim):
   of=int(sm[k,1]);a0=a+of;n0=ns[k];f=np.r_[X[k,:n0],p[k,:h],np.repeat(p[k,h-1],m+1)];xx=f[a0:a0+l+h]
   if len(xx)!=l+h:continue
   cols.append(xx);cols0.append(xx-Se[k,np.arange(a0,a0+l+h)%m]);sims.append(si)
  if len(cols)<2:continue
  X0=np.stack(cols,axis=1);Z0=np.stack(cols0,axis=1);sims=np.array(sims);dy=np.diff(V);sy=np.std(dy)+1e-6
  sd=np.std(np.diff(Z0[:l],axis=0),axis=0)+1e-5
  yn=V/sy;zn=Z0/sd;tn=np.arange(l+ h)
  nlag=min(l//4,max(3,min(8,m)))
  d1=zn[1:l]-zn[:l-1];d2=(zn[nlag:l]-zn[:l-nlag])/np.sqrt(nlag)
  y1=np.diff(yn);y2=(yn[nlag:]-yn[:-nlag])/np.sqrt(nlag)
  # standardized multi-scale differences prevent spurious regression on trending levels.
  xx=np.vstack([d1-d1.mean(axis=0),(d2-d2.mean(axis=0))*.72]);yy=np.r_[y1-y1.mean(),(y2-y2.mean())*.72]
  # conservative ridge to reduce overfitting when peers are collinear
  penalty=(.35+(1.-np.minimum(sims,1.))**2*3.2)*max(3.,l*.14)
  inv=xx.T@xx+np.diag(penalty);coef=np.linalg.solve(inv,xx.T@yy)
  error=np.std(yy-xx@coef)/(np.std(yy)+1e-4);conf[i,1]=max(0.,1-error**2)
  coef*=sy/sd
  coef=np.maximum(-.35*np.abs(coef).max(),coef)
  v=X0@coef;res=Y-v[:l];cent=np.median(res);ep=localpred(np.exp(np.clip(res-cent,-14,14)),m,h)
  # model idiosyncratic residual after projecting the common factor
  q=ep[:,[1,2,4,11,13,14,25,27,35,37]].mean(1)+cent+v[l:]
  out[i,:h,0]=q
  # local shrinkage for inverse-transform and calendar effects
  v=Z0@coef;res=V-v[:l];level=np.mean(res[-min(5,l):]);out[i,:h,1]=v[l:]+Se[i,np.arange(n,n+h)%m]+level
 return out,conf
if __name__=='__main__':
 from stack import *
 from makeds import data
 rs=records();cfg=json.load(open('/tmp/exp/stack.json'))
 for f in (1,2,3):
  X=members(f);p=stackpred(rs,X,biasfeat(rs,data(f,False),X),cfg)
  from factor import factor
  fc,cf=factor(rs,p,f);wt=np.clip((cf-.58)*1.7,0,.83)[:,None];base=(1-wt)*p+wt*fc[:,:,0]
  v,conf=multi(rs,p,f);np.savez(f'/tmp/exp/multi{f}.npz',v=v,c=conf,base=base)
  Y=test_arrays(rs,f);w0=np.clip((conf[:,0]-.52)*2.,0,1)*np.clip((conf[:,1]-.25)*1.75,0,1)
  for w1 in (0,.3,.55,.85):
   wt=(w1*w0)[:,None];score(np.exp((1-wt)*base+wt*v[:,:,0]),Y,rs,True)
