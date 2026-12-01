import numpy as np
from numba import njit
from datautils import features
import torch
from torch import nn
CONTEXT=128;H=48
@njit(cache=True)
def neural_features(y,h,m,f,cat):
 x,c,l,s=features(y,h,m,f,cat);n=len(y)
 out=np.zeros(128+128+127+3*48+12,dtype=np.float32)
 for k in range(128):
  if k<n:out[k]=(y[n-1-k]-l)/s;out[128+k]=1.
 out[256:383]=x[0,:127]
 for j in range(3):
  jj=1 if j==0 else (3 if j==1 else 5)
  for k in range(h):out[383+j*48+k]=(c[jj,k]-l)/s
 out[527+f]=1;out[533+cat]=1
 base=np.zeros(48,dtype=np.float32)
 for k in range(h):base[k]=(0.7*c[3,k]+0.3*c[2,k]-l)/s
 return out,base,l,s
class Net(nn.Module):
 def __init__(self,width=384,blocks=3):
  super().__init__();self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(539,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,128+48)) for _ in range(blocks)])
  for b in self.blocks:nn.init.zeros_(b[-1].weight);nn.init.zeros_(b[-1].bias)
 def forward(self,x,base):
  hist=x[:,:128];ex=x[:,128:];p=base
  for block in self.blocks:
   r=block(torch.cat([hist,ex],1));hist=hist-r[:,:128];p=p+r[:,128:]
  return p

class TrendNet(nn.Module):
 def __init__(self,width=384,blocks=3):
  super().__init__();self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(539,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,131)) for _ in range(blocks)])
  for b in self.blocks:nn.init.zeros_(b[-1].weight);nn.init.zeros_(b[-1].bias)
 def forward(self,x,base):
  hist=x[:,:128];ex=x[:,128:];p=base
  t=torch.arange(1,49,device=x.device,dtype=x.dtype)[None,:]/x[:,375,None].clamp_min(1)
  # scale trend corrections by the forecast seasonal profile
  sf=x[:,383:431]+x[:,376,None]
  mask=torch.arange(48,device=x.device)[None,:]<x[:,375,None]
  mu=(sf*mask).sum(1,keepdim=True)/mask.sum(1,keepdim=True)
  sf=(sf/mu.clamp_min(.1)).clamp(.2,5.)
  for block in self.blocks:
   r=block(torch.cat([hist,ex],1));hist=hist-r[:,:128];coef=r[:,128:]
   p=p+(coef[:,0,None]+coef[:,1,None]*t+coef[:,2,None]*t*t)*sf
  return p
