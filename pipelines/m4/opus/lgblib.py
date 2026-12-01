import numpy as np, lightgbm as lgb
LCFG={'YEARLY':(20,8),'QUARTERLY':(24,8),'MONTHLY':(36,6),'WEEKLY':(52,10),'DAILY':(28,6),'HOURLY':(168,4)}
CATS=['Demographic','Finance','Industry','Macro','Micro','Other']
def feats(win):
    mask=~np.isnan(win); cnt=np.maximum(mask.sum(1,keepdims=True),1)
    scale=np.maximum(np.nansum(np.abs(win),1,keepdims=True)/cnt,1e-6)
    x=win/scale-1
    return x,scale[:,0]
def build(recs,freq,ends_back):
    L,K=LCFG[freq]; h=recs[0]['horizon']
    X=[];Y=[]
    for k in ends_back:
        W=[];T=[];C=[];keep=[]
        for r in recs:
            y=np.asarray(r['y'],float); e=len(y)-k
            if k>0 and (e<2): continue
            w=np.full(L,np.nan); s=y[max(0,e-L):e]; w[L-len(s):]=s
            W.append(w); C.append(CATS.index(r['category']) if r['category'] in CATS else -1); 
            T.append(y[e:e+h] if k>0 else np.full(h,np.nan))
        W=np.array(W);T=np.array(T);C=np.array(C)
        x,sc=feats(W)
        n=len(W)
        base=np.column_stack([x,C,np.isnan(W).sum(1)])
        for st in range(h):
            X.append(np.column_stack([base,np.full(n,st)])); Y.append(T[:,st]/sc-1)
    return np.vstack(X),np.concatenate(Y)
def train_predict(recs,freq,rounds=500,seed=0):
    L,K=LCFG[freq]; h=recs[0]['horizon']
    ends=[h+j*max(1,h//2) for j in range(K)]
    X,Y=build(recs,freq,ends)
    ok=np.isfinite(Y); X=X[ok];Y=np.clip(Y[ok],-5,20)
    m=lgb.train(dict(objective='l1',learning_rate=0.05,num_leaves=127,min_data_in_leaf=100,feature_fraction=0.8,bagging_fraction=0.7,bagging_freq=1,verbose=-1,num_threads=int(__import__("os").environ.get("LGB_THREADS","6")),seed=seed),
                lgb.Dataset(X,Y,categorical_feature=[L]),rounds)
    Xp,_=build(recs,freq,[0])
    W=[]
    for r in recs:
        y=np.asarray(r['y'],float); w=np.full(L,np.nan); s=y[-L:]; w[L-len(s):]=s; W.append(w)
    _,sc=feats(np.array(W))
    p=m.predict(Xp).reshape(h,len(recs)).T
    return (p+1)*sc[:,None]
