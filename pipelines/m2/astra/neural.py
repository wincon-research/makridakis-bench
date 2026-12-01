import torch
from torch import nn
class Net(nn.Module):
 def __init__(self,n):
  super().__init__();self.net=nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1));self.skip=nn.Linear(n,1,bias=False)
  nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias);nn.init.zeros_(self.skip.weight)
 def forward(self,x):return self.net(x).squeeze(-1)+self.skip(x).squeeze(-1)
