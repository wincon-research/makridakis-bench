import numpy as np,torch
from torch import nn
from forecast import baseline
from tabular import CATS

def sample(y,h,m,cat):
 y=np.asarray(y,float);n=len(y);scale=max(np.mean(np.abs(y[-min(n,max(4,2*m)):])),1e-8);z=y/scale
 l=np.pad(z[-60:],(max(0,60-n),0),mode='edge');mask=np.arange(60)>=max(0,60-n)
 meta=np.array([m/12,h/18,n/120]+[cat==c for c in CATS]+[np.mean(z),np.std(z),np.std(np.diff(z)),z[-1]-z[0]],float)
 b=np.pad(baseline(y,h,m)/scale,(0,18-h),mode='edge')
 return np.concatenate([l,mask,meta]).astype('float32'),b.astype('float32'),scale

class Net(nn.Module):
 def __init__(self,kind=0):
  super().__init__();self.kind=kind;self.dim=136
  self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(136 if j==0 else 136,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,78)) for j in range(3)])
  if kind==1:self.mlp=nn.Sequential(nn.Linear(136,256),nn.ReLU(),nn.Dropout(.05),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,18))
 def forward(self,x,b):
  # normalized input, remove level to simplify global trend learning
  level=x[:,59:60];xx=torch.cat([x[:,:60]-level,x[:,60:]],1)
  if self.kind==1:return b+self.mlp(xx)
  out=b
  for block in self.blocks:
   z=block(xx);xx=torch.cat([xx[:,:60]-z[:,:60],xx[:,60:]],1);out=out+z[:,60:]
  return out
