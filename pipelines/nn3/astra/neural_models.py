import torch
from torch import nn
class MLP(nn.Module):
 def __init__(self,kind='mlp',width=128):
  super().__init__();self.kind=kind
  if kind=='linear':self.net=nn.Linear(48,18)
  else:self.net=nn.Sequential(nn.Linear(48,width),nn.ReLU(),nn.Dropout(.1),nn.Linear(width,width),nn.ReLU(),nn.Dropout(.1),nn.Linear(width,18))
  nn.init.zeros_(self.net.weight if kind=='linear' else self.net[-1].weight);nn.init.zeros_(self.net.bias if kind=='linear' else self.net[-1].bias)
 def forward(self,x):
  base=x[:,-12:].mean(1,keepdim=True)
  return base+self.net(x-base)
class NBeats(nn.Module):
 def __init__(self):
  super().__init__();self.blocks=nn.ModuleList([nn.Sequential(nn.Linear(48,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,66)) for _ in range(3)])
  for b in self.blocks:nn.init.zeros_(b[-1].weight);nn.init.zeros_(b[-1].bias)
 def forward(self,x):
  base=x[:,-12:].mean(1,keepdim=True);x=x-base;p=base.repeat(1,18)
  for block in self.blocks:
   z=block(x);x=x-z[:,:48];p=p+z[:,48:]
  return p

def make_model(kind):return NBeats() if kind=='nbeats' else MLP(kind)
