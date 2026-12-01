import numpy as np
from numba import njit
from common import *
from features import slope
def extra_rows(rs,I,T,H):
 V=np.zeros((len(I),H,24),dtype='float32')
 ys=[np.log(np.maximum(1e-12,r['y'])) for r in rs]
 for j,(i,t) in enumerate(zip(I.astype(int),T.astype(int))):
  r=rs[i];m=r['season_length'];x=ys[i][:t];h=r['horizon'];V[j]=exrow(x,m,h,H)
 return V
@njit(cache=True)
def exrow(x,m,h,H):
 t=len(x);v=np.zeros((H,24));xx=x-x[-min(t,3):].mean();dx=np.diff(x)
 for j in range(H):
  ph=(t+j)%m;v[j,0]=ph;v[j,1]=np.sin(2*np.pi*ph/m);v[j,2]=np.cos(2*np.pi*ph/m);v[j,3]=t;v[j,4]=t%m
  v[j,5]=x[0];v[j,6]=np.min(xx);v[j,7]=np.max(xx);v[j,8]=np.mean(xx)
  vals=xx[ph::m]
  if len(vals):
   v[j,9]=np.mean(vals);v[j,10]=np.median(vals);v[j,11]=vals[-1];v[j,12]=slope(vals);v[j,13]=np.std(vals);v[j,14]=np.min(vals)
  if len(dx):v[j,15]=np.min(dx);v[j,16]=np.max(dx);v[j,17]=np.median(dx);v[j,18]=np.mean(np.abs(dx))
  v[j,19]=np.mean(xx[-min(t,5):]);v[j,20]=slope(xx[-min(t,4):]);v[j,21]=slope(xx[-min(t,8):]);v[j,22]=min(20.,(xx[-1]-np.min(xx))/(.005+np.std(xx)))
  v[j,23]=np.mean(xx==0)
 return v
def advfeat(rs,ds,ez,train):
 F,U,A,D,S,I,T=ds;E,Z=ez
 B=E[:,:,[1,2,4,11,14,25,26,28,37,38]].mean(-1)
 ev=np.clip((E-B[:,:,None])/S[:,None,None],-18,18)
 idx=[0,1,2,4,7,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,25,26,31,34,35,37,38,46]
 zv=Z[:,[0,2,7,10,11,13,19,22,25,37],:5]/S[:,None,None]
 fg=np.column_stack([F[:,:56],F[:,114:],np.clip(zv.reshape(len(Z),-1),-12,12)])
 msk=np.isfinite(D) if train else np.ones(D.shape,bool);row,j=np.where(msk)
 ex=extra_rows(rs,I,T,A.shape[1]);X=np.concatenate([fg[row],U[row,j],ev[row,j][:,idx],ex[row,j]],axis=-1)
 ds0=np.clip((D[row,j]+A[row,j]-B[row,j])/S[row],-26,26)
 return X,ds0,B,row,j
def fit(fold,tag,iters):
 from makeds import data
 from metafeat import mzdata
 import lightgbm as lgb
 rs=records();ds=data(fold,True);vs=data(fold,False)
 X,y,B,r,j=advfeat(rs,ds,mzdata(fold,True),True)
 XX,_,BB,rr,jj=advfeat(rs,vs,mzdata(fold,False),False)
 S=ds[4][r];I=ds[5][r].astype(int);A=ds[2];Y=test_arrays(rs,fold);true=ds[3][r,j]+A[r,j]
 w=np.exp(np.clip(B[r,j]-true,-2.5,2.7))*S.clip(.005,1.)**.40 / np.maximum(.4,np.sqrt(np.bincount(I)[I]/600))
 if tag==1:w*=(1+np.minimum(ds[-1][r]/45,1.))
 train=lgb.Dataset(X,label=y,weight=w,params={'max_bin':63},free_raw_data=True)
 params=dict(objective='regression_l1',num_leaves=31 if tag==0 else 37,min_data_in_leaf=230,max_bin=63,feature_fraction=.75,bagging_fraction=.72,bagging_freq=1,learning_rate=.05,lambda_l2=1.,verbosity=-1,num_threads=3,seed=789+tag,force_col_wise=True,extra_trees=tag==1)
 model=lgb.train(params,train,num_boost_round=iters)
 for it in sorted(set([140,350,iters])):
  pred=model.predict(XX,num_iteration=it,num_threads=2);p=BB.copy();p[rr,jj]+=np.clip(pred*vs[4][rr],-2,2);print('advtree',fold,tag,it,flush=True)
  if fold:score(np.exp(p),Y,rs,True);np.save(f'/tmp/exp/advt{tag}_{it}_{fold}.npy',np.exp(p))
  else:model.save_model(f'/tmp/exp/advt{tag}_{it}.txt',num_iteration=it)
if __name__=='__main__':
 import sys
 fit(*map(int,sys.argv[1:]))
