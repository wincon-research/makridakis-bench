import numpy as np,pandas as pd,lightgbm as lgb,time
from feats2 import *
CATS=['item_id','dept_id','cat_id','store_id','state_id']
def make_train(Y,T,Pd,snap,C,cd,agg,nori=150,seed=0,span=3*365):
    rng=np.random.default_rng(seed);n=Y.shape[0]
    origs=np.unique(rng.integers(T-span,T-1,size=nori))
    dfs=[];ys=[]
    for t in origs:
        hmax=np.minimum(28,T-t)
        h=(rng.integers(0,1000,size=n)%hmax)+1
        df=build(Y,t,h,Pd,snap,C,cd,agg);y=Y[np.arange(n),t+h-1]
        keep=df.age.values>0
        dfs.append(df[keep]);ys.append(y[keep])
    return pd.concat(dfs,ignore_index=True),np.concatenate(ys)
def predict_all(models,Y,T,Pd,snap,C,cd,agg,cols):
    n=Y.shape[0];out=np.zeros((n,28))
    for h in range(1,29):
        X=build(Y,T,np.full(n,h),Pd,snap,C,cd,agg)[cols]
        out[:,h-1]=np.mean([m.predict(X) for m in models],0)
    return out
def fit_lgb(X,y,cols,obj='tweedie',nr=400,lr=0.05,seed=1,leaves=127,tw=1.1):
    params=dict(objective=obj,learning_rate=lr,num_leaves=leaves,min_data_in_leaf=100,feature_fraction=0.7,bagging_fraction=0.7,bagging_freq=1,lambda_l2=1,verbose=-1,num_threads=8,seed=seed)
    if obj=='tweedie':params['tweedie_variance_power']=tw
    ds=lgb.Dataset(X[cols],y,categorical_feature=[c for c in CATS if c in cols])
    return lgb.train(params,ds,nr)
