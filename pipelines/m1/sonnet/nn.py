import numpy as np, torch, torch.nn as nn
CFG={'MONTHLY':dict(L=36,H=18,m=12),'QUARTERLY':dict(L=16,H=8,m=4),'YEARLY':dict(L=12,H=6,m=1)}
CATS=['MACRO1','MACRO2','MICRO1','MICRO2','MICRO3','INDUST','FINANC','DEMOGR','OTHER']
def feats(win,n_real,L,m,cat):
    # win: length L (padded left with first real value)
    lev=np.mean(win[-max(m,3):]) if m>1 else win[-1]
    x=np.log(np.maximum(win,1e-3)/lev)
    mask=(np.arange(L)>=L-n_real).astype(float)
    c=np.zeros(len(CATS)+1); c[CATS.index(cat) if cat in CATS else -1]=1
    return np.concatenate([x,mask,c,[np.log(lev)/10, n_real/L]]),lev
def get_window(y,end,L):
    s=y[max(0,end-L):end]; n=len(s)
    if n<L: s=np.r_[np.repeat(s[0],L-n),s]
    return s,n
def build_train(series,freq,min_n=6,stride=1):
    c=CFG[freq];L,H,m=c['L'],c['H'],c['m']
    X=[];Y=[];W=[]
    for y,cat in series:
        for end in range(min_n,len(y)-1,stride):
            s,n=get_window(y,end,L)
            f,lev=feats(s,n,L,m,cat)
            t=y[end:end+H]; k=len(t)
            yy=np.ones(H);ww=np.zeros(H);yy[:k]=t/lev;ww[:k]=1
            X.append(f);Y.append(yy);W.append(ww)
    return np.array(X,np.float32),np.array(Y,np.float32),np.array(W,np.float32)
class Net(nn.Module):
    def __init__(s,d,H,hid=256,dr=0.1):
        super().__init__()
        s.f=nn.Sequential(nn.Linear(d,hid),nn.ReLU(),nn.Dropout(dr),nn.Linear(hid,hid),nn.ReLU(),nn.Dropout(dr),nn.Linear(hid,H))
    def forward(s,x): return s.f(x)
def train_nn(X,Y,W,seed,epochs=60,lr=2e-3,hid=256,dr=0.1,wd=1e-4,dev='cuda'):
    torch.manual_seed(seed);np.random.seed(seed)
    Xt=torch.tensor(X,device=dev);Yt=torch.tensor(Y,device=dev);Wt=torch.tensor(W,device=dev)
    net=Net(X.shape[1],Y.shape[1],hid,dr).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd)
    n=len(X);bs=256;steps=epochs*((n+bs-1)//bs)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps)
    for ep in range(epochs):
        perm=torch.randperm(n,device=dev)
        for i in range(0,n,bs):
            idx=perm[i:i+bs]
            p=torch.exp(net(Xt[idx]))  # ratio positive
            loss=((torch.abs(p-Yt[idx])/Yt[idx])*Wt[idx]).sum()/Wt[idx].sum()
            opt.zero_grad();loss.backward();opt.step();sch.step()
    net.eval();return net
def predict(nets,series,freq):
    c=CFG[freq];L,H,m=c['L'],c['H'],c['m'];out=[]
    F=[];Ls=[]
    for y,cat in series:
        s,n=get_window(y,len(y),L);f,lev=feats(s,n,L,m,cat);F.append(f);Ls.append(lev)
    Xt=torch.tensor(np.array(F,np.float32),device='cuda')
    with torch.no_grad(): P=np.mean([torch.exp(n_(Xt)).cpu().numpy() for n_ in nets],0)
    return P*np.array(Ls)[:,None]
