import numpy as np, pandas as pd, torch, torch.nn as nn, math, time
DEV='cuda'
def cal_day_feats(cal):
    """per-day feature arrays (ndays,) : dow onehot(7), event1, event2 ; snap (3, ndays)"""
    n=len(cal)
    dow=np.zeros((n,7),np.float32); dow[np.arange(n), cal['wday'].values-1]=1
    ev1=cal['event_name_1'].notna().values.astype(np.float32)
    ev2=cal['event_name_2'].notna().values.astype(np.float32)
    snap=np.stack([cal['snap_CA'].values,cal['snap_TX'].values,cal['snap_WI'].values]).astype(np.float32)
    F=np.concatenate([dow,ev1[:,None],ev2[:,None]],1)  # n x 9
    return F, snap

class Net(nn.Module):
    def __init__(self, L, H, nemb, hid=512, dropout=0.1):
        super().__init__()
        self.embs=nn.ModuleList([nn.Embedding(c,d) for c,d in nemb])
        ed=sum(d for _,d in nemb)
        din=L+H*10+1+ed
        self.net=nn.Sequential(nn.Linear(din,hid),nn.GELU(),nn.Dropout(dropout),nn.Linear(hid,hid//2),nn.GELU(),nn.Dropout(dropout),nn.Linear(hid//2,H))
    def forward(self,x,calf,s,cats):
        e=[m(c) for m,c in zip(self.embs,cats)]
        z=torch.cat([x,calf.flatten(1),s[:,None]]+e,1)
        return self.net(z)

def train_predict(Y, F, snap, cats, state_idx, cat_sizes, t_pred, L=112, H=28, epochs_steps=6000, bs=4096, lr=2e-3,
                  seed=0, t_min_frac=None, log=print, hid=512, dropout=0.1, lw=0.0, loss_type='mse', wk=0, sw=112):
    """Y: (N,T) training history (np). F:(ndays,9) day feats; snap:(3,ndays). cats: (N,k) int codes.
    t_pred: anchor day index for predictions (days t_pred..t_pred+H-1). Returns (N,H) predictions raw scale."""
    torch.manual_seed(seed); np.random.seed(seed)
    N,T=Y.shape
    Yg=torch.tensor(Y,device=DEV)
    Fg=torch.tensor(F,device=DEV)               # ndays x 9
    Sg=torch.tensor(snap,device=DEV)            # 3 x ndays
    st=torch.tensor(state_idx,device=DEV).long()
    cg=torch.tensor(cats,device=DEV).long()
    tmin=L; tmax=T-H  # anchors t in [tmin,tmax]
    if t_min_frac is not None: tmin=max(L,int(t_min_frac))
    ar_L=torch.arange(-L,0,device=DEV); ar_H=torch.arange(H,device=DEV)
    ar_W=torch.arange(-7*wk,0,device=DEV) if wk>0 else None
    def build(i,t):
        win=Yg[i[:,None],t[:,None]+ar_L[None,:]]          # B x L
        s=win[:,-sw:].mean(1)+0.1
        days=t[:,None]+ar_H[None,:]                          # B x H
        calf=torch.cat([Fg[days], Sg[st[i][:,None],days][...,None]],-1)  # B x H x 10
        x=torch.log1p(win/s[:,None])
        if wk>0:
            lw_=Yg[i[:,None],t[:,None]+ar_W[None,:]]/s[:,None]   # B x 7wk
            x=torch.cat([x,torch.log1p(lw_.reshape(len(i),wk,7).mean(2))],1)
        return x,calf,torch.log1p(s),s,days
    net=Net(L+wk,H,[(c,d) for c,d in cat_sizes],hid=hid,dropout=dropout).to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=epochs_steps,pct_start=0.1)
    t0=time.time(); net.train()
    for step in range(epochs_steps):
        i=torch.randint(0,N,(bs,),device=DEV)
        t=torch.randint(tmin,tmax+1,(bs,),device=DEV)
        x,calf,ls,s,days=build(i,t)
        y=Yg[i[:,None],t[:,None]+ar_H[None,:]]/s[:,None]
        p=net(x,calf,ls,[cg[i,k] for k in range(cg.shape[1])])
        w=(s/s.mean())**lw if lw!=0 else torch.ones_like(s)
        if loss_type=='poi':
            mu=torch.nn.functional.softplus(p)+1e-3
            loss=(w[:,None]*(mu-y*torch.log(mu))).mean()
        elif loss_type=='huber':
            loss=(w[:,None]*torch.nn.functional.huber_loss(p,y,reduction='none',delta=2.0)).mean()
        else:
            loss=(w[:,None]*(p-y)**2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); sched.step()
        if step%1000==0 or step==epochs_steps-1: log(f'step {step} loss {loss.item():.4f} t={time.time()-t0:.1f}s')
    net.eval()
    with torch.no_grad():
        i=torch.arange(N,device=DEV); t=torch.full((N,),t_pred,device=DEV,dtype=torch.long)
        x,calf,ls,s,days=build(i,t)
        p=net(x,calf,ls,[cg[i,k] for k in range(cg.shape[1])])
        if loss_type=='poi': p=torch.nn.functional.softplus(p)+1e-3
        pred=(p*s[:,None]).clamp(min=0).cpu().numpy()
    return pred
