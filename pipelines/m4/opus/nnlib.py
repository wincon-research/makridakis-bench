import numpy as np, torch, torch.nn as nn, time
DEV='cuda'
CFG={'YEARLY':dict(L=20,LH=30),'QUARTERLY':dict(L=24,LH=40),'MONTHLY':dict(L=54,LH=90),
     'WEEKLY':dict(L=65,LH=260),'DAILY':dict(L=42,LH=300),'HOURLY':dict(L=168,LH=500)}
CATS=['Demographic','Finance','Industry','Macro','Micro','Other']
class Net(nn.Module):
    def __init__(s,inp,h,w=512,depth=4):
        super().__init__()
        s.inp=nn.Linear(inp,w)
        s.blocks=nn.ModuleList([nn.Sequential(nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,w)) for _ in range(depth)])
        s.out=nn.Sequential(nn.ReLU(),nn.Linear(w,h))
    def forward(s,x):
        z=s.inp(x)
        for b in s.blocks: z=z+b(z)
        return s.out(z)

def make_in(win, cat):
    # win (B,L) with nan; returns features, scale
    mask=~torch.isnan(win)
    w0=torch.where(mask,win,torch.zeros_like(win))
    cnt=mask.sum(1,keepdim=True).clamp(min=1)
    scale=(w0.abs().sum(1,keepdim=True)/cnt).clamp(min=1e-6)
    xn=torch.where(mask,win/scale-1,torch.zeros_like(win)).clamp(-10,10)
    return torch.cat([xn,mask.float(),cat],1),scale

def train_predict(recs, freq, steps=4000, bs=1024, seed=0, lr=1e-3, loss='smape', verbose=False, lmult=1.0, width=512):
    torch.manual_seed(seed); np.random.seed(seed)
    c=CFG[freq]; L=max(4,int(round(c['L']*lmult))); LH=c['LH']; h=recs[0]['horizon']
    W=L+LH+h
    N=len(recs)
    P=np.full((N,W),np.nan,dtype=np.float32)
    for i,r in enumerate(recs):
        y=np.asarray(r['y'][-W:],np.float32); P[i,W-len(y):]=y
    cat=np.zeros((N,len(CATS)),np.float32)
    for i,r in enumerate(recs):
        if r.get('category') in CATS: cat[i,CATS.index(r['category'])]=1
    first=np.argmax(~np.isnan(P),1)
    lo=np.maximum(first+min(3,0)+2, L)  # end index e: need >=2 obs in input, e>=L
    lo=np.maximum(first+2, L)
    hi=W-h  # inclusive
    valid=hi>=lo
    Pt=torch.tensor(np.nan_to_num(P,nan=np.nan),device=DEV)
    Ct=torch.tensor(cat,device=DEV)
    lo_t=torch.tensor(lo,device=DEV); cnt_t=torch.tensor(np.maximum(hi-lo+1,0),device=DEV)
    vidx=torch.tensor(np.where(valid)[0],device=DEV)
    net=Net(2*L+len(CATS),h,w=width).to(DEV)
    opt=torch.optim.Adam(net.parameters(),lr=lr)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=steps,pct_start=0.1)
    ar=torch.arange(L+h,device=DEV)
    t0=time.time()
    for st in range(steps):
        si=vidx[torch.randint(len(vidx),(bs,),device=DEV)]
        e=lo_t[si]+(torch.rand(bs,device=DEV)*cnt_t[si]).long()
        cols=(e[:,None]-L)+ar[None]
        seg=Pt[si[:,None],cols]
        win=seg[:,:L]; tgt=seg[:,L:]
        x,scale=make_in(win,Ct[si])
        p=net(x)*scale+scale
        if loss=='smape':
            l=(2*(p-tgt).abs()/(p.abs()+tgt.abs()+1e-8)).mean()
        else:
            l=((p-tgt).abs()/scale).mean()
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.0); opt.step(); sched.step()
        if verbose and st%1000==0: print(st,l.item(),time.time()-t0,flush=True)
    net.eval(); out=[]
    with torch.no_grad():
        for s in range(0,N,8192):
            win=Pt[s:s+8192,W-L:]
            x,scale=make_in(win,Ct[s:s+8192])
            out.append((net(x)*scale+scale).cpu().numpy())
    return np.concatenate(out).astype(np.float64)
