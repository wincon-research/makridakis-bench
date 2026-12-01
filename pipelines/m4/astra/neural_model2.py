import torch
from torch import nn
import torch.nn.functional as F
class Block(nn.Module):
 def __init__(self,L,H,width,pool,down):
  super().__init__();self.L=L;self.H=H;self.pool=pool;self.down=down
  self.net=nn.Sequential(nn.Linear((L+pool-1)//pool,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Dropout(.05),nn.Linear(width,width),nn.ReLU())
  self.back=nn.Linear(width,L);self.fore=nn.Linear(width,max(1,(H+down-1)//down));nn.init.zeros_(self.fore.weight);nn.init.zeros_(self.fore.bias)
 def forward(self,x):
  z=F.avg_pool1d(x[:,None,:],self.pool,ceil_mode=True).squeeze(1) if self.pool>1 else x
  z=self.net(z);b=self.back(z);f=self.fore(z)
  if self.down>1:f=F.interpolate(f[:,None,:],size=self.H,mode='linear',align_corners=False).squeeze(1)
  return b,f
class Net(nn.Module):
 def __init__(self,L,H,width=512):
  super().__init__();self.L=L;self.H=H
  self.blocks=nn.ModuleList([Block(L,H,width,p,d) for p,d in [(8,4),(4,2),(2,1),(1,1)]])
 def forward(self,x):
  mean=x.mean(1,keepdim=True);scale=x.std(1,keepdim=True).clamp_min(x.abs().mean(1,keepdim=True)*.03+1e-5)
  z=(x-mean)/scale;out=torch.zeros((x.shape[0],self.H),device=x.device)
  for block in self.blocks:b,f=block(z);z=z-b;out=out+f
  return out*scale+mean
