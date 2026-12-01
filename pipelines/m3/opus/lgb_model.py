import numpy as np, lightgbm as lgb
from nn import windows, lastwin, prep, LMAP
def train_predict(series,h,freq,params=None):
    L=LMAP[freq]
    X,M,Y=windows(series,L,h)
    Z,sc=prep(X,M)
    feats=lambda Z,M: np.c_[Z, M.sum(1)]
    F=feats(Z,M)
    Xp,Mp=lastwin(series,L); Zp,scp=prep(Xp,Mp); Fp=feats(Zp,Mp)
    T=np.log(np.maximum(Y/sc,1e-3))
    out=np.zeros((len(Fp),h))
    p=dict(objective='l1',learning_rate=0.05,num_leaves=63,min_data_in_leaf=50,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,verbose=-1,num_threads=8)
    for k in range(h):
        b=lgb.train(p,lgb.Dataset(F,T[:,k]),num_boost_round=300)
        out[:,k]=b.predict(Fp)
    return np.exp(out)*scp
