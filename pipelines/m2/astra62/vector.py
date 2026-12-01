import numpy as np
from empiri import weightedq
def bvar(Y,h):
 # rows time x series. Mixed deterministic trends/integrated and stationary factors.
 n,K=Y.shape;X=np.log(Y);t=np.arange(n);dx=np.diff(X,axis=0);trend=(t-t.mean())[:,None] * (((t-t.mean())[:,None]*X).sum(0)/np.sum((t-t.mean())**2))
 ratio=dx.std(0)/(np.std(X-trend,axis=0)+.000001)
 stat=ratio>.49
 out={}
 for hl in [18.,60.,200.]:
  wt=2**((t-n+1)/hl);mu=np.average(X,weights=wt,axis=0)
  Z=dx.copy();Z[:,stat]=(X[1:]-mu)[:,stat];mz=np.average(Z,weights=wt[1:],axis=0);scl=(np.average((Z-mz)**2,weights=wt[1:],axis=0)+1e-10)**.5
  Z=(Z-mz)/scl
  for p in [2,4]:
   for lam in [.15,.55]:
    A=np.concatenate([Z[p-l:-l] for l in range(1,p+1)],axis=1);v=Z[p:];w=wt[1+p:];u=np.average(A,weights=w,axis=0);E=A-u;vm=np.average(v,weights=w,axis=0);AA=(E.T*w)@E;AB=(E.T*w)@(v-vm)
    cp=[]
    for i in range(K):
     pri=np.array([float(l==0 and j==i)*(.65 if stat[i] else .15) for l in range(p) for j in range(K)])
     pen=np.array([((1+l)/lam)**2*(1 if j==i else 3) for l in range(p) for j in range(K)])
     cp.append(pri+np.linalg.solve(AA+np.diag(pen),AB[:,i]-AA@pri))
    C=np.array(cp).T;b=vm-u@C
    res=(v-(A@C+b))*scl;err=np.average(res**2,weights=w,axis=0)
    ys=[];his=list(Z[-p:]);lv=X[-1]
    for k in range(h):
     z=b+np.concatenate(his[-p:][::-1])@C;his.append(z);new=z*scl+mz;lv=np.where(stat,new+mu,lv+new)
     ys.append(np.exp(lv-.80*err*np.where(stat,1.15,min(2.5,k+1.))))
    out['bvar_%g_%d_%g'%(hl,p,lam)]=np.array(ys)
 return out
def analog(Y,h,s=4):
 # Analogue conditional distributions of future growth, accounting for autocorrelated history
 n,K=Y.shape;X=np.log(Y);F=[];anchor=[]
 for j in range(K):
  x=X[:,j];f=[]
  for k in [1,2,4,8,16]:
   f.append(x-np.r_[np.repeat(x[0],min(k,len(x))),x[:-k]])
  sm=np.cumsum(x);sm=sm/np.arange(1,n+1);f.append(x-sm)
  f=np.stack(f,1);F.append((f-f.mean(0))/(f.std(0)+.001))
  anchor.append(x)
 F=np.stack(F,1);out={};closer=np.sqrt(np.mean((F-F[-1])**2,axis=-1))
 for use in ['uni','panel']:
  for nb in [6,18,48]:
   pred=[]
   for k in range(1,h+1):
    z=X[k:]-X[:-k];p=[]
    for j in range(K):
     dis=closer[:-k,j].copy()
     if use=='panel':dis+=.85*closer[:-k].mean(1)
     dist=dis[min(8,n//4):];ordk=sorted(dist)[min(nb,len(dist))-1]+.001
     wt=np.exp(-1.6*(dist/ordk)**2)*2**((np.arange(len(dist))-len(dist))/80)
     tgt=z[-len(dist):,j];w=wt*np.exp(np.clip(-tgt,-2,2));d=weightedq(tgt,w)*.85+.15*np.average(tgt,weights=w)
     p.append(np.exp(X[-1,j]+d))
    pred.append(p)
   out['analog_%s_%d'%(use,nb)]=np.array(pred)
 return out
