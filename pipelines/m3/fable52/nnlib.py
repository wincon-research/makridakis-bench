import numpy as np, torch, torch.nn as nn

class Block(nn.Module):
    def __init__(s, din, L, h, w, nl):
        super().__init__()
        layers=[]; d=din
        for _ in range(nl): layers+=[nn.Linear(d,w),nn.ReLU()]; d=w
        s.fc=nn.Sequential(*layers); s.b=nn.Linear(w,L); s.f=nn.Linear(w,h)
    def forward(s,x):
        z=s.fc(x); return s.b(z), s.f(z)

class NBeats(nn.Module):
    def __init__(s, L, h, w=256, nb=8, nl=3):
        super().__init__()
        s.L=L; s.h=h
        s.blocks=nn.ModuleList([Block(2*L,L,h,w,nl) for _ in range(nb)])
    def forward(s, x, m):
        res=x; f=0
        for b in s.blocks:
            bc,fc=b(torch.cat([res,m],1))
            res=(res-bc)*m; f=f+fc
        return f + x[:,-1:]

def make_inputs(ys, L, sw=None):
    """last L values of each series, left padded; normalized by mean of valid."""
    n=len(ys); X=np.zeros((n,L),np.float32); M=np.zeros((n,L),np.float32); S=np.ones(n,np.float32)
    for i,y in enumerate(ys):
        w=np.asarray(y[-L:],dtype=np.float64)
        if len(w)==0: continue
        sc=np.mean(np.abs(w if sw is None else w[-sw:])); sc=sc if sc>0 else 1.0
        X[i,L-len(w):]=w/sc; M[i,L-len(w):]=1; S[i]=sc
    return X,M,S

def make_windows(ys, L, h, min_in=4, max_back=None, sw=None):
    Xs=[];Ms=[];Ys=[];YMs=[]
    for y in ys:
        n=len(y)
        lo=min_in if max_back is None else max(min_in,n-max_back)
        for t in range(lo,n):
            w=y[max(0,t-L):t]; sc=np.mean(np.abs(w if sw is None else w[-sw:])); sc=sc if sc>0 else 1.0
            x=np.zeros(L,np.float32); m=np.zeros(L,np.float32)
            x[L-len(w):]=w/sc; m[L-len(w):]=1
            tg=y[t:t+h]; yy=np.zeros(h,np.float32); ym=np.zeros(h,np.float32)
            yy[:len(tg)]=tg/sc; ym[:len(tg)]=1
            Xs.append(x);Ms.append(m);Ys.append(yy);YMs.append(ym)
    return [np.stack(a) for a in (Xs,Ms,Ys,YMs)]

def train(ys, L, h, seed=0, steps=2000, bs=1024, w=256, nb=8, nl=3, lr=1e-3, dev='cuda', eval_fn=None, eval_every=500, max_back=None, sw=None):
    torch.manual_seed(seed); np.random.seed(seed)
    X,M,Y,YM=[torch.tensor(a,device=dev) for a in make_windows(ys,L,h,max_back=max_back,sw=sw)]
    net=NBeats(L,h,w,nb,nl).to(dev); net.sw=sw
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
    N=X.shape[0]; g=torch.Generator(device=dev); g.manual_seed(seed)
    for st in range(1,steps+1):
        idx=torch.randint(0,N,(bs,),device=dev,generator=g)
        p=net(X[idx],M[idx]); y=Y[idx]; ym=YM[idx]
        loss=(200*torch.abs(p-y)/(torch.abs(p).detach()+torch.abs(y)+1e-3)*ym).sum()/ym.sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); sched.step()
        if eval_fn is not None and st%eval_every==0: eval_fn(net,st)
    return net

@torch.no_grad()
def predict(net, ys, dev='cuda'):
    net.eval()
    X,M,S=make_inputs(ys,net.L,getattr(net,'sw',None))
    p=net(torch.tensor(X,device=dev),torch.tensor(M,device=dev)).cpu().numpy()
    net.train()
    return p*S[:,None]
