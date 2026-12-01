import numpy as np, torch
from torch import nn

def nn_features(y):
 y=np.asarray(y,dtype=np.float32);n=len(y);s=max(np.mean(y[-12:]),1e-3);z=np.log(np.maximum(y/s,.001))
 lag=np.array([z[-k] if k<=n else 0 for k in range(1,49)],dtype=np.float32)
 mask=np.array([float(k<=n) for k in range(1,49)],dtype=np.float32)
 seas=np.array([np.median(z[np.arange(n)%12==(n+h)%12][-3:]) if np.any(np.arange(n)%12==(n+h)%12) else 0 for h in range(18)],dtype=np.float32)
 ex=[]
 for k in [3,6,12,24,48]:ex.extend([np.mean(z[-k:]),np.std(z[-k:])])
 return np.r_[lag,mask,seas,ex,np.log(n)].astype(np.float32),s

class Net(nn.Module):
 def __init__(self,kind=0):
  super().__init__();self.kind=kind
  self.layers=nn.Sequential(nn.Linear(125,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,18))
  nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)
 def forward(self,x):
  return self.layers(x)+(.5*x[:,96:114] if self.kind==0 else 0.)
