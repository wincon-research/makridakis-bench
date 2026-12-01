import numpy as np, torch, torch.nn as nn
dev='cuda'
HH=512;NL=4;DR=0.1
CFG={'YEARLY':dict(L=12,ep=30),'QUARTERLY':dict(L=16,ep=30),'MONTHLY':dict(L=36,ep=30),'OTHER':dict(L=24,ep=30)}
def make_x(y,end,L):
    # window of y[:end], last L, left padded
    w=np.asarray(y[max(0,end-L):end],float)
    k=len(w)
    x=np.zeros(L);m=np.zeros(L)
    x[L-k:]=w;m[L-k:]=1
    sc=w[-min(k,max(3,L//3)):].mean() if k>0 else 1.0
    return x/sc,m,sc
def build(recs,L,h,minlen=3):
    X=[];M=[];Y=[];YM=[]
    for r in recs:
        y=np.asarray(r['y'],float);n=len(y)
        for end in range(max(minlen,n-h-60 if False else minlen),n):
            x,m,sc=make_x(y,end,L)
            t=y[end:end+h]/sc
            tt=np.zeros(h);tm=np.zeros(h);tt[:len(t)]=t;tm[:len(t)]=1
            X.append(x);M.append(m);Y.append(tt);YM.append(tm)
    return [np.array(a,dtype=np.float32) for a in (X,M,Y,YM)]
class Net(nn.Module):
    def __init__(s,L,h,H=512,nl=4,drop=0.1):
        super().__init__()
        layers=[];d=2*L
        for i in range(nl):
            layers+=[nn.Linear(d,H),nn.ReLU(),nn.Dropout(drop)];d=H
        s.body=nn.Sequential(*layers);s.out=nn.Linear(H,h);s.L=L
    def forward(s,x,m):
        base=x[:,-1:]  # last (normalised) value
        return base+s.out(s.body(torch.cat([x,m],1)))
def smape_loss(p,y,ym):
    l=2*(p-y).abs()/(p.abs()+y.abs()+1e-6)
    return (l*ym).sum()/ym.sum()
def nn_forecast(recs,seeds=3,verbose=False,epochs=None):
    out={}
    for fr in sorted(set(r['frequency'] for r in recs)):
        rs=[r for r in recs if r['frequency']==fr];h=rs[0]['horizon'];c=CFG[fr];L=c['L']
        X,M,Y,YM=build(rs,L,h)
        # drop windows where input has <3 obs or no targets
        keep=(M.sum(1)>=3)&(YM.sum(1)>=1)
        X,M,Y,YM=[a[keep] for a in (X,M,Y,YM)]
        Xt,Mt,Yt,YMt=[torch.tensor(a,device=dev) for a in (X,M,Y,YM)]
        N=len(Xt)
        # test inputs
        tx=[make_x(r['y'],len(r['y']),L) for r in rs]
        TX=torch.tensor(np.array([a[0] for a in tx],dtype=np.float32),device=dev)
        TM=torch.tensor(np.array([a[1] for a in tx],dtype=np.float32),device=dev)
        sc=np.array([a[2] for a in tx])
        preds=[]
        for s in range(seeds):
            torch.manual_seed(s)
            net=Net(L,h,H=HH,nl=NL,drop=DR).to(dev);ep=epochs or c['ep']
            bs=1024;steps=ep*(N//bs+1)
            opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4)
            sch=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=steps)
            net.train()
            for e in range(ep):
                perm=torch.randperm(N,device=dev)
                for i in range(0,N,bs):
                    idx=perm[i:i+bs]
                    if len(idx)<2: sch.step();continue
                    loss=smape_loss(net(Xt[idx],Mt[idx]),Yt[idx],YMt[idx])
                    opt.zero_grad();loss.backward();opt.step();sch.step()
            net.eval()
            with torch.no_grad(): preds.append(net(TX,TM).cpu().numpy())
        P=np.median(preds,0)*sc[:,None]
        for r,p in zip(rs,P): out[r['series_id']]=p
    return out
