import numpy as np, torch, torch.nn as nn
import models as M
L=24; H=18

def prep(y, m):
    """deseasonalize on given history; return deseasonalized series, idx, mult"""
    return M.deseason(np.asarray(y,float), m)

def feat(d, t, m):
    """features from deseasonalized history d[:t]"""
    w = d[max(0,t-L):t]
    sc = np.mean(np.abs(w[-12:])); sc = sc if sc>0 else 1.0
    x = np.full(L, np.nan); x[L-len(w):] = w/sc
    return x, sc

def windows(series, ms, minhist=18, deseas=True):
    X=[];Y=[];Mk=[];
    for y,m in zip(series,ms):
        y=np.asarray(y,float); n=len(y)
        d = prep(y,m)[0] if deseas else y
        for t in range(minhist, n):
            x,sc=feat(d,t,m)
            tg=np.zeros(H); mk=np.zeros(H); k=min(H,n-t)
            tg[:k]=d[t:t+k]/sc; mk[:k]=1
            X.append(x);Y.append(tg);Mk.append(mk)
    return np.array(X),np.array(Y),np.array(Mk)

def xnn(X):
    mask=np.isfinite(X).astype(np.float32)
    Xf=np.where(np.isfinite(X),X,1.0).astype(np.float32)-1.0
    return np.concatenate([Xf,mask],1)

class Net(nn.Module):
    def __init__(s, din, hid=256, drop=0.1):
        super().__init__()
        s.f=nn.Sequential(nn.Linear(din,hid),nn.ReLU(),nn.Dropout(drop),nn.Linear(hid,hid),nn.ReLU(),nn.Dropout(drop),nn.Linear(hid,hid),nn.ReLU(),nn.Linear(hid,H))
        s.skip=nn.Linear(din,H)
    def forward(s,x): return s.f(x)+s.skip(x)

def train_nn(X,Y,Mk,seeds=5,epochs=60,lr=1e-3,hid=256,wd=1e-4,dev=None):
    dev=dev or ('cuda' if torch.cuda.is_available() else 'cpu')
    Xt=torch.tensor(xnn(X),device=dev);Yt=torch.tensor(Y,dtype=torch.float32,device=dev)-1.0;Mt=torch.tensor(Mk,dtype=torch.float32,device=dev)
    nets=[]
    for s in range(seeds):
        torch.manual_seed(s); net=Net(Xt.shape[1],hid).to(dev)
        opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
        n=len(Xt); bs=256; steps=epochs*((n+bs-1)//bs)
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=steps)
        g=torch.Generator(device=dev); g.manual_seed(s)
        for ep in range(epochs):
            net.train(); perm=torch.randperm(n,device=dev,generator=g)
            for i in range(0,n,bs):
                b=perm[i:i+bs]; xb=Xt[b]
                xb=xb+0.0  # no aug
                p=net(xb); loss=((p-Yt[b]).abs()*Mt[b]).sum()/Mt[b].sum()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        nets.append(net.eval())
    return nets

def predict_nn(nets, series, ms, deseas=True):
    dev=next(nets[0].parameters()).device; out=[]
    for y,m in zip(series,ms):
        y=np.asarray(y,float); n=len(y)
        d,idx,mult = prep(y,m) if deseas else (y,None,None)
        x,sc=feat(d,n,m)
        with torch.no_grad():
            xt=torch.tensor(xnn(x[None]),device=dev)
            p=np.mean([net(xt).cpu().numpy()[0] for net in nets],0)
        f=(p+1.0)*sc
        out.append(M.reseason(f,idx,mult,n,m) if deseas else f)
    return out

def lgb_data(X,Y,Mk):
    n=len(X)
    st=np.array([np.nanmean(X[:,-3:],1),np.nanmean(X[:,-6:],1),np.nanstd(X[:,-12:],1),X[:,-1]-np.nanmean(X[:,-12:],1),np.nanmean(X[:,-12:],1)-np.where(np.isfinite(X[:,:12]).any(1),np.nanmean(np.where(np.isfinite(X[:,:12]),X[:,:12],np.nan),1) if True else 0,np.nan)]).T
    F=np.concatenate([X,st],1)
    return F

def train_lgb(X,Y,Mk,seed=0):
    import lightgbm as lgb
    F=lgb_data(X,Y,Mk); rows=[];tg=[]
    for h in range(H):
        k=Mk[:,h]>0
        rows.append(np.concatenate([F[k],np.full((k.sum(),1),h)],1)); tg.append(Y[k,h])
    A=np.concatenate(rows);b=np.concatenate(tg)
    mdl=lgb.LGBMRegressor(objective='l1',n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=50,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_lambda=1.0,random_state=seed,verbose=-1,n_jobs=4)
    mdl.fit(A,b)
    return mdl

def predict_lgb(mdl, series, ms, deseas=True):
    out=[]
    for y,m in zip(series,ms):
        y=np.asarray(y,float); n=len(y)
        d,idx,mult = prep(y,m) if deseas else (y,None,None)
        x,sc=feat(d,n,m)
        F=lgb_data(x[None],None,None)
        A=np.concatenate([np.repeat(F,H,0),np.arange(H)[:,None]],1)
        f=mdl.predict(A)*sc
        out.append(M.reseason(f,idx,mult,n,m) if deseas else f)
    return out

def ridge_pred(series, ms, alpha=100.0, deseas=True, Lr=24):
    """Pooled per-horizon ridge on scaled (deseasonalized) windows; fit on the given histories, deterministic."""
    global L
    from sklearn.linear_model import Ridge
    Lold = L; L = Lr
    try:
        X, Y, Mk = windows(series, ms, deseas=deseas); A = xnn(X).astype(np.float64)
        Xp = []; meta = []
        for y, m in zip(series, ms):
            y = np.asarray(y, float)
            d, idx, mult = prep(y, m) if deseas else (y, None, None)
            x, s = feat(d, len(y), m); Xp.append(x); meta.append((s, idx, mult, len(y), m))
        Ap = xnn(np.array(Xp)).astype(np.float64); out = np.zeros((len(series), H))
        for h in range(H):
            k = Mk[:, h] > 0
            out[:, h] = Ridge(alpha=alpha).fit(A[k], Y[k, h]-1).predict(Ap)+1
    finally:
        L = Lold
    return [M.reseason(out[j]*meta[j][0], meta[j][1], meta[j][2], meta[j][3], meta[j][4]) if deseas else out[j]*meta[j][0] for j in range(len(series))]
