import numpy as np,lightgbm as lgb
from features import Features

def recursive_predict(model,y,m,cal,p,c,rounds=None,threads=2):
 yy=np.pad(y[:,:c].copy(),((0,0),(0,28)));f=Features(yy,m,cal,p);out=[];s=np.arange(len(y))
 for t in range(c,c+28):
  x=f.make(s,t,t);pred=model.predict(x,num_iteration=rounds,num_threads=threads).astype('float32');pred=np.maximum(pred,0);out.append(pred)
  f.y[:,t]=pred;f.cs[:,t+1:]+=pred[:,None];f.zs[:,t+1:]+=(pred>0)[:,None]
  for g,gy,gcs in f.groups:
   v=np.bincount(g,weights=pred,minlength=len(gy));gy[:,t]=v;gcs[:,t+1:]+=v[:,None]
 return np.stack(out,1)
if __name__=='__main__':
 import os,time,json,argparse
 from data import load,Metric
 pa=argparse.ArgumentParser();pa.add_argument('--tag',default='rec');pa.add_argument('--cut',type=int,default=28);pa.add_argument('--rounds',type=int,default=900);a=pa.parse_args();y,m,cal,p=load(cache=True);c=y.shape[1]-a.cut;f=Features(y,m,cal,p);rng=np.random.default_rng(987);n=3000000;s=rng.integers(0,len(y),n);t=rng.integers(c-730,c,n);x=f.make(s,t,t);z=y[s,t];names=f.names;del f
 metric=Metric(y,m,p,c) if a.cut else None
 train=lgb.Dataset(x,label=z,categorical_feature=list(range(5)),feature_name=names);params=dict(objective='tweedie',tweedie_variance_power=1.1,learning_rate=.05,num_leaves=127,min_data_in_leaf=150,feature_fraction=.85,bagging_fraction=.85,bagging_freq=1,lambda_l2=1,num_threads=3,verbosity=-1,seed=987,force_col_wise=True)
 st=time.time();best=[100]
 def cb(env):
  it=env.iteration+1
  if it in [200,400,600,900]:
   pred=recursive_predict(env.model,y,m,cal,p,c,threads=2);score=metric.score(pred) if metric else 0;print(a.tag,it,score,'time',time.time()-st,flush=True)
   if score<best[0] or metric is None:
    best[0]=score;env.model.save_model('/work/'+a.tag+'.txt');np.save('/work/'+a.tag+'_val.npy',pred);json.dump({'score':score,'iter':it,'params':params},open('/work/'+a.tag+'_result.json','w'))
 model=lgb.train(params,train,num_boost_round=a.rounds,callbacks=[cb])
