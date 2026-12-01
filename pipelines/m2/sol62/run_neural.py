import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys, numpy as np
import torch
from torch import nn
from harness import *
from features import *
from collections import defaultdict

torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')
ARCHS=['nn','nn_noi','nn_reg']
class Model(nn.Module):
    def __init__(self,nf,nv,arch):
        super().__init__()
        self.arch=arch
        self.nf=nf-(len(GROUPS) if arch=='nn_noi' else 0)
        self.nv=nv
        self.feat=nn.Sequential(nn.Linear(self.nf,64),nn.SiLU(),nn.Dropout(.20),nn.Linear(64,40),nn.SiLU(),nn.Dropout(.15))
        self.fore=nn.Sequential(nn.Linear(40+nv,46),nn.SiLU(),nn.Dropout(.14),nn.Linear(46,1))
        self.mean=nn.Linear(40,2)
        nn.init.zeros_(self.fore[-1].weight)
        nn.init.zeros_(self.fore[-1].bias)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
    def forward(self,a,d,raw):
        w=self.feat(a[:,:self.nf])
        b=self.fore(torch.cat((w[:,None,:].expand(-1,d.shape[1],-1),d),dim=-1)).squeeze(-1)
        dr=self.mean(w)
        b=b+dr[:,0,None]+dr[:,1,None]*(raw[:,:,10]-.4)
        sigma=torch.clamp(raw[:,:,13]*.035+.29,.26,.4)
        return torch.exp(sigma*torch.tanh(b))

def fit(rs,data,m,arch,seed=1828,save=False):
    use=torch.device('cuda')
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    A,D,B,Y,I,Age=data
    rat,w=get_train(rs,data,m)
    fit_ids=np.flatnonzero(w.sum(axis=-1)>0)
    test_ids=test_indices(rs,data,m,include_short=m==0)
    if not len(fit_ids) or not len(test_ids):return {}
    X,D0,R,W=map(lambda x:torch.tensor(x,device=use,dtype=torch.float32),(A,D,rat,w))
    xm=X[fit_ids].mean(0); xs=X[fit_ids].std(0).clamp_min(.055)
    dm=D0[fit_ids].reshape(-1,D0.shape[-1]).mean(0)
    ds=D0[fit_ids].reshape(-1,D0.shape[-1]).std(0).clamp_min(.07)
    X=((X-xm)/xs).clamp(-7,7); DX=((D0-dm)/ds).clamp(-7,7)
    net=Model(X.shape[-1],DX.shape[-1],arch).to(use)
    epochs={'nn':65,'nn_noi':66,'nn_reg':34}[arch]
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0019,weight_decay=.09 if arch=='nn_reg' else .05)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.00027)
    snapshots=[]
    checkpoints=[]
    for ep in range(epochs):
        net.train()
        order=rng.permutation(fit_ids)
        batch=192
        for ix0 in range(0,len(order),batch):
            ix=order[ix0:ix0+batch]
            a=X[ix]; d=DX[ix]
            a=a+torch.randn_like(a)*.045
            d=d+torch.randn_like(d)*.035
            p=net(a,d,D0[ix])
            error=(p-R[ix])
            ap=torch.sqrt(error**2+.015**2)
            loss=(ap*W[ix]).sum()/W[ix].sum()+(.075 if arch=='nn_reg' else .034)*torch.mean((p-1.)**2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
            optimizer.step()
        sched.step()
        if ep in sorted(set([epochs//4-1,epochs//2-1,epochs*3//4-1,epochs-1])):
            net.eval()
            with torch.no_grad():
                snapshots.append(net(X[test_ids],DX[test_ids],D0[test_ids]).cpu().numpy())
            if save:
                checkpoints.append({k:v.cpu().clone() for k,v in net.state_dict().items()})
    if save:
        torch.save(dict(models=checkpoints,arch=arch,nf=A.shape[-1],nv=D.shape[-1],xm=xm.cpu(),xs=xs.cpu(),dm=dm.cpu(),ds=ds.cpu()),f'{arch}_{seed}.pt')
    out={}
    for suffix,pred in [('_quick',(snapshots[0]+snapshots[1])*.5),('',np.mean(snapshots[1:],axis=0)),('_shr',.45+.55*np.mean(snapshots[1:],axis=0))]:
        out[arch+suffix]={(I[ix],m):B[ix,:rs[I[ix]]['horizon']]*pred[j,:rs[I[ix]]['horizon']] for j,ix in enumerate(test_ids)}
    return out
if __name__=='__main__':
    _,RS=load()
    dat=np.load('features_tmp.npz');DATA=[dat[f'arr_{i}'] for i in range(6)]
    archs=[a for a in sys.argv[1:] if a in ARCHS] or ARCHS
    final='final' in sys.argv
    seeds=[int(a) for a in sys.argv[1:] if a.isdigit()] or [1828]
    folds=[0] if final else list(OFFSETS)
    out=defaultdict(dict)
    for m in folds:
        for arch in archs:
            ds=[fit(RS,DATA,m,arch,s,final) for s in seeds]
            for k in ds[0]:
                out[k].update(blend(*[(1/len(ds),z[k]) for z in ds]))
        if m%12==0:print('done',m,flush=True)
        if m in [24,48,72,120]:
            export('cv_nn_partial.pkl',dict(out))
    export('cv_nn.pkl' if not final else 'full_nn.pkl',dict(out))
    if not final:bench(RS,out,print_detail=True)
