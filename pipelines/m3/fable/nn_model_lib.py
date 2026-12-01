import numpy as np, torch, torch.nn as nn
def prep(X):
    X=X.copy(); L=(X.shape[1]-7)//2
    x=X[:,:L]; lx=X[:,L:2*L]; ex=X[:,2*L:]
    mask=np.isnan(lx).astype(np.float32)
    lx=np.nan_to_num(lx,nan=0.0); ex=np.nan_to_num(ex,nan=0.0)
    ex[:,0]=np.log1p(ex[:,0]); ex[:,1]=np.log1p(ex[:,1])
    cat=np.eye(7)[ex[:,2].astype(int)%7]
    return np.concatenate([lx,mask,ex[:,3:],cat],1).astype(np.float32)
class Net(nn.Module):
    def __init__(s,d,h,w=512):
        super().__init__(); s.f=nn.Sequential(nn.Linear(d,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,h))
    def forward(s,x): return s.f(x)
