import numpy as np, torch, torch.nn as nn
LIN={'YEARLY':20,'QUARTERLY':32,'MONTHLY':72,'WEEKLY':52,'DAILY':56,'HOURLY':168}
class MLP(nn.Module):
    def __init__(s,L,H,w=512):
        super().__init__()
        s.net=nn.Sequential(nn.Linear(2*L,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,H))
    def forward(s,x,m): return s.net(torch.cat([x,m],1))
def make_input(Xw):
    m=torch.isfinite(Xw).float(); x=torch.nan_to_num(Xw,0.0)
    sc=(x.abs()*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp(min=1); sc=sc.clamp(min=1e-3)
    return x/sc, m, sc
def predict(model,X,H,L,dev):
    Xt=torch.tensor(X[:,-L:],dtype=torch.float32,device=dev)
    if Xt.shape[1]<L: Xt=torch.cat([torch.full((Xt.shape[0],L-Xt.shape[1]),float('nan'),device=dev),Xt],1)
    x,m,sc=make_input(Xt)
    with torch.no_grad(): p=model(x,m)*sc
    return p.clamp(min=0).cpu().numpy()
