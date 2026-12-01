import numpy as np, torch, torch.nn as nn, json
L=24; H=18
def windows(y, L, H, stride=1):
    X=[];T=[]
    for e in range(L, len(y)-H+1, stride):
        X.append(y[e-L:e]); T.append(y[e:e+H])
    return X,T
def prep(x):
    s=np.mean(x[:,-12:],1,keepdims=True)+1e-6
    return s
def make(series, L=None, H=H):
    L=L or globals()["L"]
    X=[];T=[]
    for y in series:
        y=np.asarray(y,float)
        a,b=windows(y,L,H)
        X+=a;T+=b
    return np.array(X),np.array(T)
def feats(X):
    s=prep(X); return np.log(np.maximum(X,1e-3)/s), s
def fit_predict(train_series, pred_series, seeds=5, epochs=150, dev='cuda', loss_type='l1', hid=256, drop=0.1):
    X,T=make(train_series)
    fx,s=feats(X); ft=np.log(np.maximum(T,1e-3)/s)
    Xp=np.array([np.asarray(y,float)[-L:] if len(y)>=L else np.pad(np.asarray(y,float),(L-len(y),0),mode='edge') for y in pred_series])
    fp,sp=feats(Xp)
    fx_t=torch.tensor(fx,dtype=torch.float32,device=dev); ft_t=torch.tensor(ft,dtype=torch.float32,device=dev)
    fp_t=torch.tensor(fp,dtype=torch.float32,device=dev)
    preds=[]
    for sd in range(seeds):
        torch.manual_seed(sd)
        m=nn.Sequential(nn.Linear(L,hid),nn.ReLU(),nn.Dropout(drop),nn.Linear(hid,hid),nn.ReLU(),nn.Dropout(drop),nn.Linear(hid,H)).to(dev)
        opt=torch.optim.AdamW(m.parameters(),1e-3,weight_decay=1e-3)
        n=len(fx_t); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
        for ep in range(epochs):
            m.train(); perm=torch.randperm(n,device=dev)
            for i in range(0,n,256):
                idx=perm[i:i+256]
                o=m(fx_t[idx]); tg=ft_t[idx]
                if loss_type=='l1': loss=nn.functional.l1_loss(o,tg)
                else:
                    a=torch.exp(o);b=torch.exp(tg); loss=(2*(a-b).abs()/(a+b)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        m.eval()
        with torch.no_grad(): preds.append(m(fp_t).cpu().numpy())
    p=np.mean(preds,0)
    return np.exp(p)*sp
