import torch
from torch import nn
import torch.nn.functional as F

class Block(nn.Module):
 def __init__(self,L,H,width,pool,kind):
  super().__init__();self.L=L;self.H=H;self.pool=pool;self.kind=kind
  n=(L+pool-1)//pool
  self.net=nn.Sequential(nn.Linear(n,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU())
  self.back=nn.Linear(width,L if kind=='generic' else 3)
  self.fore=nn.Linear(width,H if kind=='generic' else 3)
  nn.init.zeros_(self.fore.weight);nn.init.zeros_(self.fore.bias)
  if kind!='generic':
   self.register_buffer('tb',torch.stack([torch.ones(L),torch.linspace(-1,0,L),torch.linspace(-1,0,L)**2]));self.register_buffer('tf',torch.stack([torch.ones(H),torch.arange(1,H+1)/L,(torch.arange(1,H+1)/L)**2]))
 def forward(self,x):
  z=F.avg_pool1d(x[:,None,:],self.pool,ceil_mode=True).squeeze(1) if self.pool>1 else x
  z=self.net(z);b=self.back(z);f=self.fore(z)
  if self.kind!='generic':b=b@self.tb;f=f@self.tf
  return b,f

class Net(nn.Module):
 def __init__(self,L,H,width=256):
  super().__init__();self.L=L;self.H=H
  self.blocks=nn.ModuleList([Block(L,H,width,1,'trend'),Block(L,H,width,4,'generic'),Block(L,H,width,2,'generic'),Block(L,H,width,1,'generic')])
 def forward(self,x):
  # Normalize each window, retain last-level identity skip.
  scale=x.abs().mean(1,keepdim=True).clamp_min(1e-6);last=x[:,-1:]/scale
  z=x/scale-last;out=torch.zeros((x.shape[0],self.H),device=x.device)
  for block in self.blocks:
   b,f=block(z);z=z-b;out=out+f
  return (out+last)*scale
