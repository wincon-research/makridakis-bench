import numpy as np
from local import decomp,seasonal
from scipy.linalg import solve
def dsfeat(y,s):
 z,t,idx,e=decomp(y,s);ss,f,sd=seasonal(z,t,idx,e,s,3.5);x=z-ss[idx]
 # apply box-cox elsewhere? relative movements scale via robust innovation magnitude
 diff=np.diff(x);d1=np.clip(np.mean(abs(diff))+.0005,.002,1.);d2=(np.sum(diff[1:]*diff[:-1])+1e-10)/(np.sum(diff[:-1]**2)+.000001)
 # noise dominant -> average recent observations; smooth changes -> no lag in current level
 alpha=np.clip(1+1.55*d2,.14,.96)
 E={};F=[]
 for tau in [.25,.6,1.35,3.,7.]:
    decay=2**(-1/(tau*s));sm=np.zeros(len(y));sm[0]=x[0];n=1
    for i in range(1,len(y)):
      n=n*decay+1;sm[i]=sm[i-1]+(x[i]-sm[i-1])/n
    E[tau]=sm
 sm=x.copy()
 for i in range(1,len(sm)):sm[i]=(1-alpha)*sm[i-1]+alpha*x[i]
 for k in [1,2,3]:
    d=x-np.r_[np.repeat(x[0],k),x[:-k]]
    F.append(d/(np.sqrt(k)*d1))
 for k in E:F.append((sm-E[k])/(d1*np.sqrt(k*s)))
 for k in [1,max(2,s//2),s]:
    d=sm-np.r_[np.repeat(sm[0],k),sm[:-k]]
    F.append(d/(np.sqrt(k)*d1))
 # stationary component - anchored level, dimensionless
 F.append((x-x.mean())/(x.std()+1e-6))
 return np.stack(F,1),x,ss,sm,d1,sd
def direct_set(y,s,h,peers):
 n=len(y);X,x,ss,sm,d1,sd=dsfeat(y,s);F=X.copy()
 others=[]
 for a in peers:
    if len(a)<n or len(a)<s+2:continue
    f=dsfeat(a[-n:],s)[0];others.append(f[:,[0,3,4,6,8,10]])
 out={}
 for mode in ['uni','panel']:
  if mode=='uni' or not others:X=F.copy()
  else:X=np.concatenate([F,np.concatenate(others,axis=1)*.65/len(others)**.35],axis=1)
  for lam in [.5,3.,18.]:
   pred=[];res=[]
   for u in range(1,h+1):
    pts=np.arange(max(2,s//2),n-u)
    if len(pts)<5:
      bpred=sm[-1];err2=sd**2
    else:
      # prior on forecast is adaptive combination of anchor & local trend, mean-reversion learned from training data
      A=X[pts];b=x[pts+u]-sm[pts];w=.5**((n-1-pts)/(s*6))
      xu=np.average(A,weights=w,axis=0);bu=np.average(b,weights=w);AA=A-xu;bb=b-bu
      sc=np.sqrt(np.average(AA**2,weights=w,axis=0)+.10);A=AA/sc
      aa=(A.T*w)@A;ab=(A.T*w)@bb;regu=lam*np.sqrt(u)*np.sqrt(n/20)
      coef=solve(aa+np.eye(len(ab))*regu,ab,assume_a='pos')
      eff=X[-1]-xu;resid=bb-A@coef
      # Cautious one-step extrapolation: multicollinear features and short history
      change=bu+np.clip(eff/sc,-3,3)@coef
      bpred=sm[-1]+change
      err2=np.average(np.minimum(resid**2,np.quantile(abs(resid),.9)**2),weights=w)
    pred.append(bpred+ss[(n+u-1)%s]);res.append(err2)
   pred=np.array(pred);adj=.65*np.minimum(.65,np.array(res))
   out['dir_%s_%g'%(mode,lam)]=np.exp(pred-adj)
 return out
