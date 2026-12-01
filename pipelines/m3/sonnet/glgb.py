import numpy as np, lightgbm as lgb
def feats(y,end,L):
    w=np.asarray(y[max(0,end-L):end],float);k=len(w)
    x=np.full(L,np.nan);x[L-k:]=w
    sc=w[-min(k,max(3,L//3)):].mean()
    xn=x/sc
    ex=[xn[-1]-xn[-2], np.nanmean(xn[-3:])-np.nanmean(xn[-6:-3]) if k>=6 else np.nan, np.nanstd(xn), k]
    return np.concatenate([xn,ex]),sc
def lgb_forecast(recs,Ls={'YEARLY':8,'QUARTERLY':12,'MONTHLY':24,'OTHER':16},nj=3,rounds=200):
    out={}
    for fr in sorted(set(r['frequency'] for r in recs)):
        rs=[r for r in recs if r['frequency']==fr];h=rs[0]['horizon'];L=Ls[fr]
        X=[];Y=[]
        for r in rs:
            y=np.asarray(r['y'],float);n=len(y)
            for end in range(4,n):
                f,sc=feats(y,end,L);t=np.full(h,np.nan);tt=y[end:end+h]/sc;t[:len(tt)]=tt
                X.append(f);Y.append(t)
        X=np.array(X);Y=np.array(Y)
        TX=[];SC=[]
        for r in rs:
            f,sc=feats(r['y'],len(r['y']),L);TX.append(f);SC.append(sc)
        TX=np.array(TX);SC=np.array(SC)
        P=np.zeros((len(rs),h))
        for k in range(h):
            m=~np.isnan(Y[:,k])
            mod=lgb.LGBMRegressor(objective='l1',n_estimators=rounds,learning_rate=0.05,num_leaves=31,min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,n_jobs=nj,verbose=-1)
            mod.fit(X[m],Y[m,k]-X[m,L-1])  # residual vs last value
            P[:,k]=(mod.predict(TX)+TX[:,L-1])*SC
        for r,p in zip(rs,P): out[r['series_id']]=p
    return out
