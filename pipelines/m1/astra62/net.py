import torch,numpy as np
from torch import nn
from torch.nn import functional as fn

class Net(nn.Module):
 def __init__(self,nf,nu,w=96,drop=.15):
  super().__init__();self.body=nn.Sequential(nn.Linear(nf,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(drop))
  self.head=nn.Sequential(nn.Linear(nu+w,w//2),nn.LayerNorm(w//2),nn.SiLU(),nn.Dropout(drop),nn.Linear(w//2,1))
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,f,u):
  v=self.body(f);x=torch.cat([v[:,None,:].expand(-1,u.shape[1],-1),u],-1)
  return self.head(x).squeeze(-1)

def packed(data,dev):
 F,U,A,D,S,I,T=[torch.tensor(a,device=dev) for a in data];return F,U,A,D,S[:,None],I.long(),T
def loadnet(path,dev):
 dd=torch.load(path,map_location=dev);mod=Net(*dd['args']);mod.load_state_dict(dd['state']);return mod.to(dev).eval()
@torch.no_grad()
def pred(net,ds):
 f,u,a,d,s,i,t=ds
 p=(net(f,u)*s).clamp(-2.,2.)+a
 return p.exp().cpu().numpy()
def train(fold,seed,epochs,tag,reg=0):
 from makeds import data
 from common import score,records,test_arrays
 torch.manual_seed(seed);np.random.seed(seed);device='cuda';torch.set_num_threads(1)
 ds=packed(data(fold,True),device);vs=packed(data(fold,False),device);f,u,a,d,s,idx,t=ds
 mask=d.isfinite();d=d.nan_to_num();u=u[:,:,:];nf=f.shape[-1];nu=u.shape[-1]
 cfg=(nf,nu,96 if reg<2 else 160,.18 if reg!=1 else .3)
 model=Net(*cfg).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.015)
 y=test_arrays(records(),fold);rs=records()
 wt=mask.float().sum(-1).clamp(min=1).sqrt()/torch.bincount(idx,minlength=len(rs)).clamp(min=1)[idx].float().sqrt()
 # uniform mixture of series and windows. Stop gradient on weights to optimize relative deviation
 for epoch in range(1,epochs+1):
  model.train();nstep=max(35,len(f)//320)
  ix=torch.multinomial(wt,nstep*256,replacement=True).view(nstep,256)
  for ids in ix:
   si=s[ids].clamp(min=.004);out=model(f[ids],u[ids]);target=d[ids]
   diff=out-target/si
   # 1/y-weighted absolute error in log space. exp(pred) cancels signed gradient at conditional optimum.
   ww=torch.exp((-target).clamp(-2.5,2.5))*si.pow(.3)
   m=mask[ids];loss=(fn.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.15,reduction='none')*ww*m).sum()/(m*ww).sum()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
  if epoch in (5,10,20,35,55,80,120,epochs):
   model.eval();p=pred(model,vs);print(tag,fold,seed,epoch,flush=True)
   if fold:score(p,y,rs,True);np.save(f'/tmp/exp/{tag}_{seed}_{epoch}_{fold}.npy',p)
   if fold==0: torch.save(dict(args=cfg,state=model.cpu().state_dict()),f'/tmp/exp/{tag}_{seed}_{epoch}.pt');model.to(device)
  if epoch in (18,45,75):
   for g in opt.param_groups:g['lr']*=.55
if __name__=='__main__':
 import sys
 train(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]) if len(sys.argv)>5 else 0)
