"""Fast training-only refit for a source bundle without fitted artifacts."""
import numpy as np
from inference import group,decode
from dataset import feat
from common import FREQS,CATS

def refit(rs,local):
 import lightgbm as lgb
 from glgb import gjoin,gpred
 train={}
 for i,r in enumerate(rs):
  y=np.asarray(r['y'],float);h=int(r['horizon']);m=max(1,int(r['season_length']))
  n=len(y)
  if n<5:continue
  fi=FREQS.index(r['frequency']) if r.get('frequency') in FREQS else 3
  ci=CATS.index(r['category']) if r.get('category') in CATS else 5
  e0=max(4,min(n-1,int(.20*n)))
  ep0=np.arange(e0,n,max(2,(n-e0)//13))
  epa=np.array([max(e0,n-v) for v in (1,2,3,5,8,max(3,h//2),h,2*h)])
  ep=np.unique(np.r_[ep0,epa])
  weights=.65/len(ep)+.35*np.exp(-.045*(n-ep))/(np.exp(-.045*(n-ep)).sum()+1e-8)
  g=train.setdefault((fi,h),[])
  for t,w in zip(ep,weights):
   ff,ss,bb,scale,pos,no=feat(y[:t],h,m,fi,ci)
   target=y[t:t+h]/scale
   if pos and np.all(target>0):target=np.log(np.maximum(1e-8,target))
   elif not pos:target=np.arcsinh(target)
   else:continue
   tar=np.full(h,np.nan,dtype='f');tar[:len(target)]=target
   g.append((ff,ss,bb.T.copy(),[scale,pos,no],tar,w*(1.4 if fi<=1 else 1.1 if fi==3 else 1.),i+t))
 ar=[]
 for (fi,h),vs in train.items():
  if not vs:continue
  X,S,B,A,Y,w0,q=map(np.array,zip(*vs))
  d=dict(X=X,S=S,B=B,A=A)
  j=np.arange(h)
  keep=np.isfinite(Y)&(((q[:,None]+j[None,:])%(3 if h>12 else 2)==0)|(j[None,:]==0))
  ii,ks=np.nonzero(keep)
  if not len(ii):continue
  xx,base,amp=gjoin(d,ii,ks,h)
  ty=((Y[ii,ks]-base)/amp).clip(-6.,6.)
  w=w0[ii]*amp**.62/np.maximum(1,keep[ii].sum(1))
  ar.append((xx,ty,w))
 if not ar:return local
 xx,yy,ww=[np.concatenate(s) for s in zip(*ar)]
 if len(yy)<900:return local
 data=lgb.Dataset(xx,yy,weight=ww/ww.mean(),categorical_feature=[0,1])
 pa=dict(objective='regression_l1',learning_rate=.064,num_leaves=20,min_data_in_leaf=57,max_bin=47,
  verbosity=-1,num_threads=3,bagging_fraction=.92,bagging_freq=1,feature_fraction=.77,lambda_l2=3.,
  force_col_wise=True,deterministic=True,seed=3319)
 model=lgb.train(pa,data,num_boost_round=125)
 out=list(local)
 for (fi,h),d in group(rs).items():
  p=decode(gpred(model,d,-1,2),d)
  for k,(i,z) in enumerate(zip(d['idx'],p)):
   w=.63
   if d['A'][k,1]>0:
    zz=np.exp(w*np.log(np.maximum(z,1e-9))+(1-w)*np.log(np.maximum(local[i],1e-9)))
   else:zz=w*z+(1-w)*local[i]
   out[i]=np.where(np.isfinite(zz),zz,local[i])
 return out
