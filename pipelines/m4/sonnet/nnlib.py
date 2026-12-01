import numpy as np, torch, torch.nn as nn
from lib import CATS
CFG = {  # L input, cap, K (cut range in horizons), min_in
 'Y':dict(L=24,cap=80,K=8,min_in=6),
 'Q':dict(L=32,cap=120,K=10,min_in=8),
 'M':dict(L=72,cap=240,K=10,min_in=12),
 'W':dict(L=104,cap=400,K=20,min_in=26),
 'D':dict(L=84,cap=400,K=20,min_in=28),
 'H':dict(L=336,cap=800,K=10,min_in=96),
}
def build_tensor(seqs,cap):
    N=len(seqs); X=np.zeros((N,cap),dtype=np.float32); V=np.zeros((N,cap),dtype=bool)
    for i,s in enumerate(seqs):
        s=np.asarray(s)[-cap:]; n=len(s)
        X[i,cap-n:]=np.log(np.maximum(s,1e-3)); V[i,cap-n:]=True
    return X,V
class Net(nn.Module):
    def __init__(s,L,H,hid=512,nl=4,drop=0.0):
        super().__init__()
        ins=2*L+len(CATS)+1
        layers=[];d=ins
        for _ in range(nl): layers+=[nn.Linear(d,hid),nn.ReLU()]+([nn.Dropout(drop)] if drop else []); d=hid
        s.body=nn.Sequential(*layers); s.out=nn.Linear(hid,H)
    def forward(s,x): return s.out(s.body(x))
def make_input(X,V,cat,e,L,m):
    """X,V: [B,cap] tensors; e: [B] exclusive end idx; returns feats, loglevel"""
    B=X.shape[0]
    ar=torch.arange(-L,0,device=X.device)[None,:]+e[:,None]
    ok=ar>=0
    arc=ar.clamp(min=0)
    x=torch.gather(X,1,arc); v=torch.gather(V,1,arc)&ok
    mm=max(m,3)
    lv=(x[:,-mm:]*v[:,-mm:]).sum(1)/v[:,-mm:].sum(1).clamp(min=1)
    xn=(x-lv[:,None])*v
    nv=v.sum(1,keepdim=True).float()
    return torch.cat([xn,v.float(),cat,torch.log1p(nv)/6],1),lv
def predict(net,X,V,cat,L,m,bs=8192):
    net.eval(); outs=[]
    with torch.no_grad():
        for i in range(0,X.shape[0],bs):
            xb,vb,cb=X[i:i+bs],V[i:i+bs],cat[i:i+bs]
            e=torch.full((xb.shape[0],),X.shape[1],device=X.device)
            f,lv=make_input(xb,vb,cb,e,L,m)
            o=net(f)+lv[:,None]
            outs.append(torch.exp(o).cpu().numpy())
    return np.concatenate(outs).astype(np.float64)
