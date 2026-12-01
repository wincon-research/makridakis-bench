import numpy as np, torch, torch.nn as nn
import os, json
LMAP=json.loads(os.environ.get('LMAP','{"MONTHLY":36,"QUARTERLY":16,"YEARLY":12,"OTHER":16}'))
def windows(series, L, h, min_ctx=3):
    X=[];M=[];Y=[]
    for y in series:
        y=np.asarray(y,float); n=len(y)
        for end in range(min_ctx, n-h+1):
            ctx=y[max(0,end-L):end]; tgt=y[end:end+h]
            x=np.full(L,ctx[0]); x[L-len(ctx):]=ctx
            m=np.zeros(L); m[L-len(ctx):]=1
            X.append(x);M.append(m);Y.append(tgt)
    return np.array(X),np.array(M),np.array(Y)
def lastwin(series,L):
    X=[];M=[]
    for y in series:
        y=np.asarray(y,float); ctx=y[-L:] if len(y) else np.ones(1)
        x=np.full(L,ctx[0]); x[L-len(ctx):]=ctx
        m=np.zeros(L); m[L-len(ctx):]=1
        X.append(x);M.append(m)
    return np.array(X),np.array(M)
class Net(nn.Module):
    def __init__(s,L,h,w=512,d=4):
        super().__init__()
        layers=[nn.Linear(2*L,w),nn.ReLU()]
        for _ in range(d-1): layers+=[nn.Linear(w,w),nn.ReLU()]
        layers+=[nn.Linear(w,h)]
        s.f=nn.Sequential(*layers)
    def forward(s,x,m): return s.f(torch.cat([x,m],1))
def prep(X,M):
    scale=X[:,-1:].copy(); scale[scale<=0]=1
    Z=np.log(np.maximum(X/scale,1e-3))*M
    return Z,scale
def train_predict(series, h, freq, seeds=5, epochs=None, dev='cuda', steps=3000):
    L=LMAP[freq]
    X,M,Y=windows(series,L,h)
    Z,sc=prep(X,M)
    Xt=torch.tensor(Z,dtype=torch.float32,device=dev);Mt=torch.tensor(M,dtype=torch.float32,device=dev)
    Yt=torch.tensor(Y/sc,dtype=torch.float32,device=dev)
    # weight windows: recent windows more important? keep uniform
    Xp,Mp=lastwin(series,L); Zp,scp=prep(Xp,Mp)
    Zp=torch.tensor(Zp,dtype=torch.float32,device=dev);Mp=torch.tensor(Mp,dtype=torch.float32,device=dev)
    preds=[]
    for s in range(seeds):
        torch.manual_seed(s)
        net=Net(L,h).to(dev); opt=torch.optim.Adam(net.parameters(),1e-3)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
        N=len(Xt); bs=1024
        for it in range(steps):
            idx=torch.randint(0,N,(bs,),device=dev)
            p=torch.exp(net(Xt[idx],Mt[idx]).clamp(-5,5)); y=Yt[idx]
            loss=(2*(p-y).abs()/(p.abs()+y.abs()+1e-8)).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            preds.append(torch.exp(net(Zp,Mp).clamp(-5,5)).cpu().numpy()*scp)
    return np.median(preds,0)
