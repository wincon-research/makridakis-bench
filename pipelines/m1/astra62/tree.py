import numpy as np,lightgbm as lgb
def flatten(ds):
 F,U,A,D,S,I,T=ds;n,h=D.shape
 # summary features rather than 36 lags for tree
 fs=F[:,list(range(42))+list(range(42,56))+list(range(78,84))+list(range(114,121))]
 X=np.concatenate((np.broadcast_to(fs[:,None,:],(n,h,fs.shape[-1])),U),axis=2).reshape(n*h,-1)
 return X
def fit(fold,tag='tree',seed=901):
 from makeds import data
 from common import records,test_arrays,score
 ds=data(fold,True);vs=data(fold,False);X=flatten(ds);XX=flatten(vs)
 F,U,A,D,S,I,T=ds;rs=records();y=test_arrays(rs,fold)
 W=np.exp(np.clip(-D,-2,2))*np.maximum(.005,S[:,None])**.35/np.maximum(.5,np.sqrt(np.bincount(I.astype(int))[I.astype(int)]/45))[:,None]
 Y=np.clip(D/S[:,None],-25,25)
 mask=np.isfinite(Y).ravel()
 train=lgb.Dataset(X[mask],label=Y.ravel()[mask],weight=W.ravel()[mask],params={'max_bin':63},free_raw_data=True)
 params=dict(objective='regression_l1',num_leaves=31,min_data_in_leaf=220,max_bin=63,feature_fraction=.83,bagging_fraction=.8,bagging_freq=1,learning_rate=.045,lambda_l2=1,verbosity=-1,num_threads=3,seed=seed,force_col_wise=True)
 model=lgb.train(params,train,num_boost_round=500)
 for it in (60,130,250,500):
  P=np.exp(np.clip(model.predict(XX,num_iteration=it,num_threads=3).reshape(vs[2].shape)*vs[4][:,None],-2.,2.)+vs[2])
  print(tag,it,flush=True)
  if fold:np.save(f'/tmp/exp/{tag}_{it}_{fold}.npy',P);score(P,y,rs,True)
  else:model.save_model(f'/tmp/exp/{tag}_{it}.txt',num_iteration=it)
if __name__=='__main__':
 import sys
 fit(int(sys.argv[1]))
