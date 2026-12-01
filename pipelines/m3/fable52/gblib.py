import numpy as np, lightgbm as lgb
CATS=['MICRO','MACRO','INDUSTRY','DEMOGRAPHIC','FINANCE','OTHER']
def feats(y, t, h, m, L, cat):
    """features for cutoff t (uses y[:t]); returns (h, F) array and scale"""
    w=y[max(0,t-L):t]; sc=np.mean(np.abs(w)); sc=sc if sc>0 else 1.0
    lag=np.full(L,np.nan); lag[L-len(w):]=w/sc
    last=lag[-1]
    base=np.concatenate([lag-last,[last, min(t,200), np.nanstd(lag), lag[-1]-lag[-2] if len(w)>1 else 0, cat]])
    F=np.empty((h,len(base)+4))
    for k in range(h):
        s1=t+k-m*((k//m)+1); s2=s1-m
        v1=y[s1]/sc-last if (m>1 and s1>=0) else np.nan
        v2=y[s2]/sc-last if (m>1 and s2>=0) else np.nan
        F[k,:len(base)]=base; F[k,len(base):]=[k,k%m if m>1 else 0,v1,v2]
    return F, sc, last
def build(ys, cats, h, m, L, max_back, min_in=4):
    X=[];Y=[]
    for y,c in zip(ys,cats):
        n=len(y)
        for t in range(max(min_in,n-max_back),n):
            F,sc,last=feats(y,t,h,m,L,c)
            k=min(h,n-t)
            X.append(F[:k]); Y.append(y[t:t+k]/sc-last)
    return np.concatenate(X), np.concatenate(Y)
def fit(ys,cats,h,m,L=None,seed=0,rounds=400,n_jobs=4,leaves=31):
    L=L or (min(3*h,36) if m>1 else 2*h)
    X,Y=build(ys,cats,h,m,L,max_back=6*h)
    mdl=lgb.LGBMRegressor(objective='l1',n_estimators=rounds,learning_rate=0.05,num_leaves=leaves,min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_lambda=1.0,random_state=seed,n_jobs=n_jobs,verbose=-1)
    mdl.fit(X,Y)
    return mdl,L
def predict(mdl,L,ys,cats,h,m):
    out=[]
    for y,c in zip(ys,cats):
        F,sc,last=feats(y,len(y),h,m,L,c)
        out.append((mdl.predict(F)+last)*sc)
    return out
