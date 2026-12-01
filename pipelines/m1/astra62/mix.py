import torch,numpy as np
from torch import nn
from torch.nn import functional as F
class Mix(nn.Module):
 def __init__(self,nf,nu,ne,w=64,reg=0):
  super().__init__();self.reg=reg
  self.body=nn.Sequential(nn.Linear(nf+45,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.18),nn.Linear(w,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.18))
  self.gate=nn.Linear(w,ne*2);self.err=nn.Linear(w,6)
  self.shift=nn.Sequential(nn.Linear(w+nu+3,48),nn.LayerNorm(48),nn.SiLU(),nn.Dropout(.16),nn.Linear(48,1))
  nn.init.zeros_(self.shift[-1].weight);nn.init.zeros_(self.shift[-1].bias);nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias)
 def forward(self,f,u,e,z,s):
  # prequential evidence compression; average by groups of experts.
  zz=z[:,[0,2,6,9,11,13,25,31,37],:5].flatten(1)
  v=self.body(torch.cat([f,zz],-1));p0=self.gate(v).reshape(len(v),2,-1);g=u[:,:,0:1]
  adj=(self.err(v)[:,None,:].tanh()*z).sum(-1)*.26-z[:,:,1]*.45-z[:,:,0]*.25
  wt=(p0[:,0:1]*(1-g)+p0[:,1:2]*g+adj[:,None,:]).softmax(-1)
  p=(wt*e).sum(-1)
  if self.reg!=2:
   ff=torch.cat([v[:,None,:].expand(-1,u.shape[1],-1),u,torch.stack([p,e.mean(-1),e.std(-1)],-1)],-1)
   lim=2.0 if self.reg==0 else .7
   p=p+lim*torch.tanh(self.shift(ff).squeeze(-1)/lim)
  return p
def mxpack(ds,ez,dev='cuda'):
 from net import packed
 f,u,a,d,s,i,t=packed(ds,dev)
 e,z=[torch.tensor(v,device=dev) for v in ez]
 e=((e-a[:,:,None])/s[:,:,None]).clamp(-30,30);z[:,:,:5]=(z[:,:,:5]/s[:,:,None]).clamp(-9,9)
 return (f,u,e,z,s,a,d,i,t)
@torch.no_grad()
def mpred(net,inputs):
 f,u,e,z,s,a,d,i,t=inputs
 return (net(f,u,e,z,s)*s+a).clip(-25,35).exp().cpu().numpy()
def loadmix(path,dev='cpu'):
 dd=torch.load(path,map_location=dev);mod=Mix(*dd['args']);mod.load_state_dict(dd['state']);return mod.to(dev).eval()
def train(fold,seed,epochs,reg):
 from makeds import data
 from metafeat import mzdata
 from common import score,records,test_arrays
 from copy import deepcopy
 torch.manual_seed(seed);np.random.seed(seed);device='cuda';torch.set_num_threads(1)
 ds=mxpack(data(fold,True),mzdata(fold,True));vs=mxpack(data(fold,False),mzdata(fold,False))
 f,u,e,z,s,a,d,idx,t=ds;rs=records();y=test_arrays(rs,fold);mask=d.isfinite();d=d.nan_to_num()
 cfg=(f.shape[1],u.shape[-1],e.shape[-1],64,reg)
 net=Mix(*cfg).to(device);avg=deepcopy(net).eval();opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.025)
 wt=mask.float().sum(-1).clamp(min=1).sqrt()/torch.bincount(idx,minlength=len(rs)).clamp(min=1)[idx].float().pow(.55)
 for epoch in range(1,epochs+1):
  net.train();nstep=max(28,len(f)//360)
  ix=torch.multinomial(wt,nstep*256,replacement=True).view(nstep,256)
  for ids in ix:
   si=s[ids].clamp(min=.004);out=net(f[ids],u[ids],e[ids],z[ids],s[ids])
   target=d[ids];ww=torch.exp((-target).clamp(-2.5,3.0))*si.pow(.25)
   diff=out-target/si;m=mask[ids];loss=(F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.18,reduction='none')*ww*m).sum()/(ww*m).sum()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.5);opt.step()
   with torch.no_grad():
    torch._foreach_lerp_(list(avg.parameters()),list(net.parameters()),.006)
  if epoch in (4,9,18,32,50,75,epochs):
   p=mpred(avg,vs);name=f'mix{reg}_{seed}_{epoch}';print(name,fold,flush=True)
   if fold:score(p,y,rs,True);np.save('/tmp/exp/'+name+f'_{fold}.npy',p)
   else:torch.save(dict(state=avg.cpu().state_dict(),args=cfg),'/tmp/exp/'+name+'.pt');avg.to(device)
  if epoch in (16,32,54):
   for g in opt.param_groups:g['lr']*=.55
if __name__=='__main__':
 import sys
 train(*[int(x) for x in sys.argv[1:]])
