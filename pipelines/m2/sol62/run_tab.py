import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
from harness import *
from features import *
import lightgbm as lgb
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys
CONFIG={
 'tabtiny':dict(num_leaves=5,min_data_in_leaf=170,max_depth=3,learning_rate=.038,reg_lambda=15.,feature_fraction=.6,bagging_fraction=.85,bagging_freq=1, n=130),
 'tab':dict(num_leaves=11,min_data_in_leaf=145,max_depth=4,learning_rate=.04,reg_lambda=15.,feature_fraction=.7,bagging_fraction=.82,bagging_freq=1, n=190),
 'tabnoi':dict(num_leaves=7,min_data_in_leaf=140,max_depth=4,learning_rate=.04,reg_lambda=15.,feature_fraction=.6,bagging_fraction=.8,bagging_freq=1, n=150),
 'tabflat':dict(num_leaves=12,min_data_in_leaf=150,max_depth=4,learning_rate=.035,reg_lambda=15.,feature_fraction=.6,bagging_fraction=.80,bagging_freq=1, n=200),
}
def transform(a,d,name):
    if name in ['tabnoi','tabflat']:
        a=a[...,:-len(GROUPS)]
    if name=='tabflat':
        d=d[...,:10]
    return np.concatenate((np.broadcast_to(a[:,None,:],(a.shape[0],d.shape[1],a.shape[-1])),d),axis=-1)

def fit_predict(rs,data,m,names=CONFIG,save=False):
    A,D,B,Y,I,Age=data
    rat,w=get_train(rs,data,m)
    ids=test_indices(rs,data,m,include_short=m==0)
    if not len(ids):return m,{}
    val=w>0
    out={}
    for name in names:
        config=CONFIG[name].copy()
        rounds=config.pop('n')
        X=transform(A,D,name)
        if not np.any(val):continue
        ds=lgb.Dataset(X[val],label=np.clip(rat[val],.14,4),weight=w[val])
        model=lgb.train(dict(objective='regression_l1',verbose=-1,num_threads=1,seed=175,force_col_wise=True,max_bin=60,**config),ds,num_boost_round=rounds)
        if save:model.save_model(f'{name}.lgb')
        pred=model.predict(X[ids].reshape(-1,X.shape[-1]),num_threads=1).reshape(-1,MAXH)
        out[name]={}
        out[name+'_shr']={}
        for j,ix in enumerate(ids):
            i=I[ix];h=rs[i]['horizon']
            p=np.clip(pred[j,:h],.52,1.54)
            out[name][i,m]=B[ix,:h]*p
            out[name+'_shr'][i,m]=B[ix,:h]*(.55*p+.45)
    out['feature_anchor']={(I[ix],m):B[ix,:rs[I[ix]]['horizon']] for ix in ids}
    return m,out
def fold(m):
    return fit_predict(RS,DATA,m,names,save=m==0 and 'final' in sys.argv)
if __name__=='__main__':
    _,RS=load()
    dat=np.load('features_tmp.npz');DATA=[dat[f'arr_{i}'] for i in range(6)]
    names=[a for a in sys.argv[1:] if a in CONFIG] or list(CONFIG)
    folds=[0] if 'final' in sys.argv else list(OFFSETS)
    out=defaultdict(dict)
    with ProcessPoolExecutor(2) as pool:
        for m,result in pool.map(fold,folds):
            for name,v in result.items():out[name].update(v)
            if m%24==0:print('done',m,flush=True)
    export('cv_tab.pkl' if folds!=[0] else 'full_tab.pkl',dict(out))
    if folds!=[0]:bench(RS,out,print_detail=True)
