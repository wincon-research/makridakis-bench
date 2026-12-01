import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np,pandas as pd
from features import fix,History
from pathlib import Path
root=Path(__file__).resolve().parent
def vintage(Z,start):
    a=Z[max(4,start-750):start];wt=.5**(np.arange(len(a)-1,-1,-1)/200);wt/=wt.sum();cv=(a*wt[:,None]).T@a;sd=cv.diagonal().clip(.03)**.5;c=cv/sd[:,None]/sd[None,:];np.fill_diagonal(c,1)
    eig,u=np.linalg.eigh(c);U=u[:,-8:];P=U@U.T;inv=np.linalg.inv(c+.14*np.eye(len(c)));E=.6*inv/inv.diagonal()+.4*(np.eye(len(c))-P)/(1-P.diagonal()).clip(.1)
    sv=np.sqrt(np.sum(E*(c@E),axis=0)).clip(.10);T=E/sv
    z=a@T;f=a@U/np.sqrt(eig[-8:].clip(.03));mu=f[:-1].mean(0);x=f[:-1]-mu;y=z[1:]-z[1:].mean(0);b=np.linalg.solve(x.T@x+len(x)*.5*np.eye(8),x.T@y)
    own=np.mean(z[1:]*z[:-1],axis=0).clip(-.4,.4)
    return (c,U,sv,T,own,U/np.sqrt(eig[-8:].clip(.03))@b,mu@b)
def feat(hist,t,Z,info):
    c,U,sv,T,own,B,intercept=info;v=fix(hist.v[t],np.nanmedian(hist.v[t]));a=Z[t-20:t+1]
    y=a@T;f=(a@U)@U.T;lead=a@B-intercept
    raw=hist.r[t-9:t+1];zero=raw==0;age=np.cumprod(zero[::-1],axis=0).sum(0)
    X=[np.log(v/np.median(v)),c.mean(0)/np.sqrt(c.mean()),np.log(sv),own,zero[-1],age.clip(0,5),a[-1],a[-2],y[-1],y[-2],f[-1],f[-2],lead[-1],lead[-2],np.ones(len(v))*np.mean(a[-1]),lead[-1]*abs(lead[-1]),own*y[-1],age*lead[-1],age*f[-1],f[-1]*sv]
    for L in (3,6,16):X.extend([y[-L:].mean(0),a[-L:].mean(0),f[-L:].mean(0),lead[-L:].mean(0)])
    return fix(np.stack(X,axis=1)).clip(-6,6)
def ridge(X,y):
    mx=X.mean(0);sx=X.std(0).clip(.05);h=design(X,mx,sx)
    coef=np.linalg.solve(h.T@h+.08*len(y)*np.eye(h.shape[1]),h.T@y)
    return mx,sx,coef
def design(x,mx,sx):
    a=((x-mx)/sx).clip(-5,5);return np.concatenate([a,np.tanh(a),np.tanh(a*a-1),np.ones(a.shape[:-1]+(1,))],-1)
def run():
    import lightgbm as lgb
    h=History(pd.read_csv('/task/prices.csv',index_col=0).ffill());n=len(h.lp);Z=fix(h.stdret).clip(-7,7);X=[];Y=[];T=[];V=[];ts=np.arange(100,n)
    for t in ts:
        if t%10==0:info=vintage(Z,t)
        x=feat(h,t,Z,info);v=fix(h.v[t],np.nanmedian(h.v[t]));rr=fix(np.expm1(h.r[t+1:t+6]))/v;tar=np.stack([rr[:1].sum(0),rr.sum(0)/np.sqrt(5)])@info[3]
        X.append(x);Y.append(tar.T.clip(-5,5));T.append(info[3]);V.append(v)
    X=np.array(X).astype('float32');Y=np.array(Y);T=np.array(T);V=np.array(V);W=np.zeros((len(X),4,100));cuts=[380,540,720,900,1080,1230,n-1,n+1];valid=np.isfinite(h.lp[ts])
    for l,hi in zip(cuts,cuts[1:]):
        tr=(ts+5<=l)[:,None]&valid;va=(ts>=l)&(ts<hi);x=X[tr];y=Y[tr];m,s,b=ridge(x,y);R=design(X[va],m,s)@b;G=[]
        for j in range(2):
            model=lgb.LGBMRegressor(n_estimators=75,learning_rate=.035,num_leaves=8,min_child_samples=480,reg_lambda=75,verbosity=-1,n_jobs=2).fit(x,y[:,j])
            G.append(model.booster_.predict(X[va].reshape(-1,X.shape[-1]),num_threads=1).reshape(R.shape[:-1]))
            if l==n-1:model.booster_.save_model(str(root/f'micro{j}.lgb'))
        if l==n-1:np.savez(root/'microcoef.npz',m=m,s=s,b=b)
        G=np.stack(G,axis=-1);ss=np.concatenate([R,G],axis=-1);ws=np.einsum('tab,tbk->tak',T[va],ss)/V[va,:,None];ws*=valid[va,:,None];ws/=np.abs(ws).sum(1,keepdims=True).clip(.00001);W[va]=ws.transpose(0,2,1)
    np.savez('/tmp/micro9.npz',w=W,ts=ts)
if __name__=='__main__':run()
def inference(hist,t):
    import lightgbm as lgb
    Z=fix(hist.stdret).clip(-7,7);info=vintage(Z,(t//10)*10);X=feat(hist,t,Z,info);d=np.load(root/'microcoef.npz');r=design(X,d['m'],d['s'])@d['b'][:,0];g=lgb.Booster(model_file=str(root/'micro0.lgb')).predict(X,num_threads=1);v=fix(hist.v[t],np.nanmedian(hist.v[t]))
    W=(info[3]@np.stack([r,g],1))/v[:,None];W*=np.isfinite(hist.lp[t])[:,None];W/=abs(W).sum(0).clip(1e-10);return W[:,0],W[:,1]
