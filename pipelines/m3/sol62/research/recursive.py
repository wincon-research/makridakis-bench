import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from common import *
from dataset import get_db,get_indices,Q
import lightgbm as lgb
import time
def cm(z,ms,w):
 v=z[:,-w:]; k=ms[:,-w:]; cnt=k.sum(1).clip(1)
 mean=(v*k).sum(1)/cnt
 s0=np.arange(w)-(w-1)*.5
 s1=s0[None,:]-((s0*k).sum(1)/cnt)[:,None]
 sl=(v*s1*k).sum(1)/((s1*s1*k).sum(1)+.002)
 sd=np.sqrt((k*(v-mean[:,None]-s1*sl[:,None])**2).sum(1)/cnt)
 return mean,sl,sd
def feat_rec(seq, X, A, k, h, softmask=None, noadd=None):
 q=len(seq)
 y=seq[:,0];z=seq[:,1];mask=seq[:,4];m=X[:,3].astype(int)
 no=(.041+.75*A[:,2]).clip(.045,1.5)**.62
 sid=np.arange(q)
 j=(64-m+k%m).clip(0,63)
 d0=seq[sid,2,j]
 fi=X[:,0];ca=X[:,1];n=X[:,2]
 recent=cm(z,mask,3)
 long=cm(z,mask,max(6,min(16,h)))
 avg=np.where(np.minimum(1.0,(long[1]*h/(long[2]+.5*no+1e-6))**2)>.6,
   .64*recent[0]+.31*(long[0]+.45*h*long[1])+.05*z[:,-1],
   .50*recent[0]+.40*z[:,-1]+.10*long[0])
 lead=k+1
 lev=avg+.45*long[1]*lead
 b=lev+d0
 ar=[fi,ca,n,h+fi*0.,m,ca*0.+k, X[:,4], no,X[:,6],X[:,7],X[:,8],d0, d0/no, (z[:,-1]-avg)/no]
 for w in [2,3,5,8,13,18,25,36,52,64]:
  a,b1,c=cm(z,mask,w)
  ar.extend([(a-avg)/no,b1/no,c/no])
  ar.append(np.minimum(1,n/w))
 for lag in [1,2,3,4,5,6,8,10,12,16,24,36]:
  ar.extend([(y[:,-lag]-avg)/no, (z[:,-lag]-avg)/no])
 for k0 in [0,1,2]:
  j=64-(k0+1)*m+(k%m)
  jj=j.clip(0,63);use=(j>=0)&(mask[sid,jj]>0)
  ar.extend([np.where(use,(y[sid,jj]-avg)/no,np.nan), np.where(use,(z[sid,jj]-avg)/no,np.nan)])
 return np.stack(ar,-1).astype('f'),b,no,d0
def train1(rs,fold,args):
 aa=[];val=[]
 for fi in range(4):
  d=get_db(fi); h=d['B'].shape[1]; t=d['ep']; y=d['Y']
  it,iv,mask,T=get_indices(d,rs,fold)
  st=3 if fi==2 else 2
  take=it&(((t+d['idx'])%st==0)|(T-t<=8))
  ix,ks=np.nonzero(take[:,None]&mask[:,:3]&np.isfinite(y[:,:3]))
  fx,b,n0,z=feat_rec(d['S'][ix],d['X'][ix],d['A'][ix],ks,h)
  pp=(y[ix,ks]-b)/n0
  rc=T[ix]-t[ix]
  w=(.50+.50*np.exp(-.067*rc))*(np.maximum(2,T[ix]-4)**(-.58))*n0**.52
  w=w*np.array([2.5,1.65,1.,2.15])[fi]
  aa.append([fx,pp,w])
  val.append({k:v[iv] for k,v in d.items()})
 x,y,w=[np.concatenate(v) for v in zip(*aa)]
 z=lgb.Dataset(x,y.clip(-6,6),weight=w/w.mean(),categorical_feature=[0,1])
 p=dict(objective='regression_l1',learning_rate=.06,num_leaves=25,min_data_in_leaf=80,max_bin=63,verbosity=-1,feature_fraction=.78,
        bagging_fraction=.90,bagging_freq=1,num_threads=args.threads,force_col_wise=True,lambda_l2=1.7,seed=1337,deterministic=True)
 print('train',fold,x.shape,flush=True)
 mo=lgb.train(p,z,num_boost_round=args.rounds)
 arr=np.full((4,len(rs),18),np.nan)
 for d in val:
  h=d['B'].shape[1]
  for j,(block,f) in enumerate([(1,.0),(2,.0),(3,.0),(3,.33)]):
   pred=forecast_rec(d,mo,block,stabilize=f,steps=args.rounds)
   pa=d['A'][:,:1]*np.exp(pred)
   arr[j,d['idx'],:h]=pa
 for j,p in enumerate(arr):
  np.save(OUT/f'{args.name}{j}_{fold}.npy',p)
  if fold:print(fold,j,report(p,truth(rs,fold),rs),flush=True)
 if fold==0:mo.save_model(OUT/f'{args.name}.txt')
def forecast_rec(d,model,block=3,stabilize=.30,steps=-1):
 X=d['X'].copy(); S=d['S'].copy(); A=d['A']; h=d['B'].shape[1]
 m=X[:,3].astype(int); sidx=np.arange(len(S))
 out=np.zeros((len(S),h))
 prior=d['B'][:,:,[4,5,7,15,19,22,23,29]].mean(-1)
 for ofs in range(0,h,block):
  vals=[]; ss=[]
  for j in range(min(block,h-ofs)):
   k=np.full(len(S),j,dtype=int)
   xx,p,n0,s0=feat_rec(S,X,A,k,h)
   z=p+model.predict(xx,num_iteration=steps,num_threads=2)*n0
   z=(1-stabilize)*z+stabilize*prior[:,ofs+j]
   vals.append(z)
   ss.append(s0)
   out[:,ofs+j]=z
  for z,s0 in zip(vals,ss):
   v=np.stack([z,z-s0,s0,z-S[:,0,-1],np.ones(len(z))],-1)
   S=np.concatenate((S[:,:,1:],v[:,:,None]),axis=2)
  X[:,2]+=len(vals)
 return out.clip(-9,7)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--name',default='rec');p.add_argument('--threads',type=int,default=2);p.add_argument('--rounds',type=int,default=180);p.add_argument('--folds',default='1,2,5,6,3,0');a=p.parse_args()
 rs=read()
 for f in map(int,a.folds.split(',')):train1(rs,f,a)
