import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd
from features import fix,scenario_probs
from pathlib import Path
root=Path(__file__).resolve().parent
def design(hist,t,d):
    v=d['v'];c=d['cor'];cov=c*v[:,None]*v[None,:];pv=np.sqrt((cov.diagonal()+cov.mean()-2*cov.mean(1)).clip(1e-8));R=hist.r[1:t+1];m=np.nanmean(R,axis=1);r=R-m[:,None];Q=[];zscore=lambda x:x-np.nanmedian(x)
    Q.extend([np.log(pv/np.median(pv)),np.log(v/np.median(v)),c.mean(0)/(c.mean()**.5),c.max(0),pv/v])
    for l in (5,10,21,42,84,168,504):
        x=r[-l:]/pv;a=np.nanmean(np.abs(x),0).clip(.035);s=np.sqrt(np.nanmean(x**2,axis=0)).clip(.035);neg=np.sqrt(np.nanmean(np.minimum(0,x)**2,0)).clip(.035)
        Q.extend([zscore(np.log(a)),zscore(np.log(s)),np.log(neg/s),np.log(a/s),np.nanmean(x.clip(-5,5),0),zscore(np.log(pv*a/.01))])
    for L in (63,252):
        x=r[-L:]/pv;xx=np.cumsum(fix(x),0);xx=(xx[5:]-xx[:-5])/np.sqrt(5);Q.extend([zscore(np.log(xx.std(0).clip(.08))),np.nanmean(x.clip(-4,4)**3,0)])
    return fix(np.stack(Q,-1)).clip(-5,5)
def targets(r,rng):
    r=fix(r);P=[]
    for block in (1,4,10):
        sgn=rng.choice([-1,1],size=(64,20//block));D=sgn@r.reshape(20//block,block,-1).sum(1)
        P.append(scenario_probs(np.r_[D,-D]))
    return np.mean(P,axis=0)
def getpars(x,y):
    mx=x.mean(0);sx=x.std(0).clip(.07);h=expand(x,mx,sx);n=len(x)
    reg=np.eye(h.shape[1])*.10*n;reg[-1,-1]=.01
    b=np.linalg.solve(h.T@h+reg,h.T@y)
    return mx,sx,b
def expand(x,mx,sx):
    x=((x-mx)/sx).clip(-4,4)
    return np.c_[x,np.tanh(x*1.4),np.tanh(abs(x)-.6),np.ones(len(x))]
def pred(h,co):
    return (expand(h,co[0],co[1])@co[2]).clip(.015,.85)
def go():
    import lightgbm as lgb
    from features import History,cats
    z=np.load('/tmp/data.npz');ts=z['ts'];cs=z['D'];vs=z['M'];Y=z['Y'];p=pd.read_csv('/task/prices.csv',index_col=0).ffill();hist=History(p);rng=np.random.default_rng(62);X=[];T=[]
    for i,t in enumerate(ts):
        X.append(design(hist,t,dict(v=vs[i],cor=cs[i])))
        T.append(targets(hist.r[t+1:t+21],rng) if t+20<len(p) else np.full((100,5),np.nan))
    X=np.stack(X);T=np.stack(T);obs=np.eye(5)[fix(Y).astype(int)];obs=(obs+obs[...,::-1])/2
    # a small weight on true ordinal extremes accounts for residual serial correlation and market drift
    TT=.82*T+.18*obs;cuts=[480,690,900,1080,ts[-1]];P=np.full_like(T,np.nan);G=P.copy()
    for j,l in enumerate(cuts):
        va=(ts>=l)&(ts<(cuts[j+1] if j+1<len(cuts) else 90000));tr=(ts+20<=l)[:,None]&np.isfinite(Y);xx=X[tr];y=TT[tr];u=X[va].reshape(-1,X.shape[-1]);co=getpars(xx,y);P[va]=pred(u,co).reshape(P[va].shape)
        if j==4:np.savez(root/'varcal.npz',mx=co[0],sx=co[1],b=co[2])
        q=[]
        for k in range(3):
            m=lgb.LGBMRegressor(n_estimators=95,num_leaves=7,min_child_samples=350,learning_rate=.035,reg_lambda=12,n_jobs=2,verbosity=-1).fit(xx,y[:,k])
            q.append(m.predict(u))
            if j==4:m.booster_.save_model(str(root/f'var{k}.lgb'))
        G[va]=np.stack([q[k] for k in [0,1,2,1,0]],1).reshape(G[va].shape)
    np.savez('/tmp/var.npz',ridge=P,tree=G,ts=ts)
if __name__=='__main__':go()
def inferred(hist,t,d):
    import lightgbm as lgb
    x=design(hist,t,d);z=np.load(root/'varcal.npz');rr=pred(x,(z['mx'],z['sx'],z['b']))
    pr=[lgb.Booster(model_file=str(root/f'var{k}.lgb')).predict(x,num_threads=1) for k in range(3)]
    return .54*rr+.46*np.stack([pr[k] for k in [0,1,2,1,0]],axis=-1)
