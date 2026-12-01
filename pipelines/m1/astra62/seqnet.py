import numpy as np,torch
from torch import nn
from torch.nn import functional as F
class SeqNet(nn.Module):
 def __init__(self,nf,nu,hmax,width=128):
  super().__init__();w=width;self.h=hmax
  self.blocks=nn.ModuleList()
  for k in [4,2,1]:
   self.blocks.append(nn.Sequential(nn.Linear(4*(64//k)+nf,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.25),nn.Linear(w,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.15)))
  self.backs=nn.ModuleList(nn.Linear(w,64) for _ in range(2));self.heads=nn.ModuleList(nn.Linear(w,4) for _ in range(3))
  self.season=nn.Sequential(nn.Linear(w+nu,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.15),nn.Linear(64,1))
  for l in (*self.heads,self.season[-1]):nn.init.zeros_(l.weight);nn.init.zeros_(l.bias)
 def forward(self,x,f,u):
  ahead=u[:,:,0];wts=torch.stack([torch.ones_like(ahead),ahead,ahead**2,torch.sqrt(ahead)],dim=-1);p=0.
  for j,k in enumerate([4,2,1]):
   v=F.avg_pool1d(x,k,k) if k>1 else x
   z=self.blocks[j](torch.cat([v.flatten(1),f],-1))
   p=p+(self.heads[j](z)[:,None,:]*wts).sum(-1)
   if j<2:
    xb=self.backs[j](z)[:,None,:];x=torch.cat([x[:,:2,:]-xb,x[:,2:,:]],1)
  cs=self.season(torch.cat([z[:,None,:].expand(-1,u.shape[1],-1),u],-1)).squeeze(-1)
  return p+cs
def spack(ds,dev):
 x,f,u,a,s,b,d,i,t,m=[torch.tensor(v,device=dev) for v in ds];return x,f,u,a,s[:,None],b[:,None],d,i.long(),t,m
@torch.no_grad()
def spred(net,ds,mode):
 x,f,u,a,s,b,d,*_=ds;p=net(x,f,u)*s+a
 if mode==0:return p.clamp(-4.,4.).exp().mul(b).cpu().numpy()
 return ((p+1).clamp(.015,30)*b).cpu().numpy()
def loadseq(path,dev='cpu'):
 ck=torch.load(path,map_location=dev);net=SeqNet(*ck['args']);net.load_state_dict(ck['state']);return net.to(dev).eval()
def train(fold,mode,seed,epochs,aug):
 from seqdata import seqds
 from common import score,records,test_arrays
 from copy import deepcopy
 torch.manual_seed(seed);torch.set_num_threads(1);dev='cuda';rs=records();y=test_arrays(rs,fold)
 ds=spack(seqds(fold,True,mode),dev);vs=spack(seqds(fold,False,mode),dev)
 x,f,u,a,s,b,d,idx,t,m=ds;mask=d.isfinite();d=d.nan_to_num();cfg=(f.shape[-1],u.shape[-1],u.shape[1],128)
 net=SeqNet(*cfg).to(dev);avg=deepcopy(net).eval();opt=torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.025)
 wt=mask.float().sum(-1).clamp(min=1).sqrt()/torch.bincount(idx,minlength=len(rs)).clamp(min=1)[idx].float().pow(.65)
 for epoch in range(1,epochs+1):
  net.train();nstep=max(35,len(x)//340)
  ix=torch.multinomial(wt,nstep*256,replacement=True).view(nstep,256)
  for ids in ix:
   xi=x[ids];fi=f[ids];ui=u[ids];di=d[ids];ai=a[ids];si=s[ids];ma=mask[ids]
   # mix compatible windows, truncation and global trend perturbations in standardized space
   if aug:
    # contiguous frequency sort, paired swap in each frequency
    sort=torch.argsort(m[ids]+torch.rand(len(ids),device=dev)*.25);j=sort.roll(1)[torch.argsort(sort)]
    lam=torch.rand(len(ids),1,device=dev)**3*.50
    lam=lam*(m[ids]==m[ids][j])[:,None]
    xi=torch.lerp(xi,xi[j],lam[:,:,None]);fi=torch.lerp(fi,fi[j],lam);ui=torch.lerp(ui,ui[j],lam[:,:,None])
    di=torch.lerp(di,torch.where(ma[j],di[j],di),lam)
   pred=net(xi,fi,ui);diff=pred-di
   if mode==0:
    weight=torch.exp((-di*si).clamp(-2.5,3.0))
   else:
    weight=1/(1.+di*si+ai).clamp(.04,20.)
   ww=weight*si.clamp(.005,1.).pow(.3)
   loss=(F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.16,reduction='none')*ww*ma).sum()/(ww*ma).sum()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.6);opt.step()
   with torch.no_grad():torch._foreach_lerp_(list(avg.parameters()),list(net.parameters()),.006)
  if epoch in (4,8,14,24,40,65,epochs):
   name=f'seq{mode}_{aug}_{seed}_{epoch}';p=spred(avg,vs,mode);print(name,fold,flush=True)
   if fold:np.save('/tmp/exp/'+name+f'_{fold}.npy',p);score(p,y,rs,True)
   else:torch.save(dict(state=avg.cpu().state_dict(),args=cfg),'/tmp/exp/'+name+'.pt');avg.to(dev)
  if epoch in (14,30,50):
   for g in opt.param_groups:g['lr']*=.55
if __name__=='__main__':
 import sys
 train(*map(int,sys.argv[1:]))
