import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np,pandas as pd
from scipy.special import ndtr
from scipy.stats import rankdata
H=20

def get_data(root='/task'):
 p=pd.read_csv(root+'/prices.csv',index_col=0).ffill();r=np.log(p).diff();m=r.mean(axis=1);ex=r.sub(m,axis=0);fs=[];names=[]
 def add(z,n,rank=True):
  fs.append(z.to_numpy());names.append(n)
  if rank:fs.append(z.rank(axis=1,pct=True).to_numpy()-.5);names.append(n+'_rank')
 for h in [1,5,10,20,40,60,120,252]:
  mom=np.log(p).diff(h);add(mom,'mom'+str(h));add(mom.sub(mom.mean(axis=1),axis=0),'rel'+str(h),False)
 for h in [10,20,60,120,252]:
  vol=r.rolling(h,min_periods=max(5,h//3)).std();add(vol,'vol'+str(h));add(ex.rolling(h,min_periods=max(5,h//3)).std(),'resvol'+str(h))
  beta=r.rolling(h,min_periods=max(5,h//3)).cov(m).div(m.rolling(h,min_periods=max(5,h//3)).var(),axis=0);add(beta,'beta'+str(h))
 for h in [20,60,120,252]:
  add(p/p.rolling(h,min_periods=10).max()-1,'draw'+str(h));add(p/p.rolling(h,min_periods=10).min()-1,'up'+str(h))
 add(r.rolling(60,min_periods=20).skew(),'skew60')
 add(r.abs().rolling(20,min_periods=10).max(),'maxabs20')
 add(r.rolling(20,min_periods=10).mean()/r.rolling(20,min_periods=10).std(),'sharpe20')
 add(r.rolling(120,min_periods=20).mean()/r.rolling(120,min_periods=20).std(),'sharpe120')
 add(r.rolling(20,min_periods=10).std()/r.rolling(120,min_periods=20).std(),'volratio')
 # Market features, shared within origin.
 for h in [5,20,60,120]:
  add(pd.DataFrame(np.tile(m.rolling(h).sum().to_numpy()[:,None],(1,100)),index=p.index),'market'+str(h),False)
 add(pd.DataFrame(np.tile(np.arange(100)[None,:],(len(p),1)),index=p.index),'asset',False)
 X=np.stack(fs,axis=2).astype('float32');X=np.nan_to_num(X,nan=0,posinf=0,neginf=0)
 fwd=(np.log(p).shift(-H)-np.log(p)).to_numpy();y=np.zeros((len(p),100,5),np.float32)
 for t in range(len(p)-H):
  v=fwd[t];ok=np.isfinite(v);inds=np.where(ok)[0];n=ok.sum()
  # Ties share occupied quintile slots.
  for val in np.unique(v[ok]):
   ids=np.where(v==val)[0];lo=np.sum(v[ok]<val);slots=np.arange(lo,lo+len(ids));cls=np.minimum(4,slots*5//n)
   y[t,ids]=np.bincount(cls,minlength=5)/len(ids)
 return p,r.to_numpy(),X,y,fwd,names

def rps(p,y):
 e=np.mean((np.cumsum(p,axis=-1)-np.cumsum(y,axis=-1))**2,axis=-1);ok=y.sum(axis=-1)>.5;return np.mean(e[ok])
def softmax(a):
 a=a-a.max(axis=-1,keepdims=True);p=np.exp(a);return p/p.sum(axis=-1,keepdims=True)
def gauss_probs(mu,sigma):
 # Equal expected quintile occupancy under independent marginal normals.
 mu=np.asarray(mu);sigma=np.maximum(sigma,.001);lo=np.full(mu.shape[:-1]+(4,),-2.);hi=-lo
 for j in range(35):
  mid=(lo+hi)/2;c=ndtr((mid[...,None,:]-mu[...,None])/sigma[...,None]).mean(axis=-2);q=np.arange(1,5)/5;lo=np.where(c<q,mid,lo);hi=np.where(c>=q,mid,hi)
 c=ndtr(((lo+hi)[...,None,:]/2-mu[...,None])/sigma[...,None]);return np.diff(np.concatenate([np.zeros(c.shape[:-1]+(1,)),c,np.ones(c.shape[:-1]+(1,))],axis=-1),axis=-1)
if __name__=='__main__':
 p,r,X,y,f,n=get_data();np.savez_compressed('/work/data.npz',X=X,y=y,r=r,f=f,dates=p.index.values,names=n);print(X.shape,n,flush=True)
