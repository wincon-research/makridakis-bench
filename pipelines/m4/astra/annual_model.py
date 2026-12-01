import torch
from torch import nn
import torch.nn.functional as F
class Net(nn.Module):
 def __init__(self,L,H,mode='level',width=256):
  super().__init__();self.L=L;self.H=H;self.mode=mode
  self.net=nn.Sequential(nn.Linear(2*L+9,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Dropout(.05),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,H))
  nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x,cat,length):
  mean=x.mean(1,keepdim=True);level=x.abs().mean(1,keepdim=True).clamp_min(1e-5);last=x[:,-1:]
  if self.mode=='std':scale=x.std(1,keepdim=True).clamp_min(level*.03);z=(x-mean)/scale;anchor=(last-mean)/scale
  elif self.mode=='log':scale=level;z=torch.log1p(x.clamp_min(0)/level);anchor=z[:,-1:];z=z-anchor
  else:scale=level;z=(x-last)/level;anchor=last/level
  mask=(torch.arange(self.L,device=x.device)[None,:]>=self.L-length[:,None]).float()
  extra=torch.cat([F.one_hot(cat,6).float(),torch.log1p(length[:,None].float())/5,x.std(1,keepdim=True)/level,last/level],1)
  out=self.net(torch.cat([z,mask,extra],1))+anchor
  if self.mode=='std':return out*scale+mean
  if self.mode=='log':return torch.expm1(out.clamp(-1,5))*scale
  return out*scale
