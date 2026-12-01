import numpy as np,pandas as pd,json,lightgbm as lgb
from data import load,Metric
from features import Features

def aggregate(y,m):
 g=pd.factorize(pd.MultiIndex.from_frame(m[['store_id','dept_id']]),sort=True)[0];ag=np.zeros((g.max()+1,y.shape[1]),np.float32);np.add.at(ag,g,y)
 meta=m.copy();meta['g']=g;meta=meta.groupby('g').first().reset_index();meta['item_id']=['aggregate_'+str(i) for i in range(len(meta))]
 return g,ag,meta

def prep(x,names):
 x=x.copy();base=.5*x[:,names.index('mean28')]+.5*x[:,names.index('mean56')]
 for j,k in enumerate(names):
  if k.startswith(('mean','cutlag','tlag','targetmean','dowmean','yearmean')):x[:,j]/=np.maximum(base,1)
 return x,base

def run(cut_offset=28):
 y,m,cal,p=load(cache=True);c=y.shape[1]-cut_offset;g,ag,meta=aggregate(y,m);f=Features(ag,meta,cal,np.ones((len(ag),len(cal)),np.float32))
 rng=np.random.default_rng(45);n=600000;s=rng.integers(0,len(ag),n);t=rng.integers(730,c,n);cc=t-rng.integers(0,28,n)
 x=f.make(s,cc,t);names=f.names;x,b=prep(x,names);yy=ag[s,t]/np.maximum(b,1)
 xv,bv=prep(f.future(c),names);metric=Metric(y,m,p,c)
 train=lgb.Dataset(x,label=yy,categorical_feature=list(range(5)),feature_name=names,weight=np.sqrt(b));best=100
 params=dict(objective='regression',learning_rate=.03,num_leaves=31,min_data_in_leaf=250,feature_fraction=.8,lambda_l2=10,verbosity=-1,num_threads=2,force_col_wise=True)
 val=ag[:,c:c+28];hist=ag[:,:c];scale=np.mean(np.diff(hist,axis=1)**2,axis=1)
 for rounds in [300,600,1000]:
  model=lgb.train(params,train,num_boost_round=rounds)
  pred=(model.predict(xv,num_threads=2)*bv).reshape(len(ag),28);score=np.mean(np.sqrt(np.mean((pred-val)**2,1)/scale));print(c,rounds,score,flush=True)
  np.save('/work/agg'+str(cut_offset)+'_'+str(rounds)+'_val.npy',pred)
  model.save_model('/work/agg'+str(cut_offset)+'_'+str(rounds)+'.txt')
if __name__=='__main__':
 import sys
 run(int(sys.argv[1]) if len(sys.argv)>1 else 28)
