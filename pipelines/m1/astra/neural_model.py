import torch
from torch import nn
class Net(nn.Module):
 def __init__(self,d,width=256,drop=.1):
  super().__init__();self.net=nn.Sequential(nn.Linear(d,width),nn.ReLU(),nn.Dropout(drop),nn.Linear(width,width),nn.ReLU(),nn.Dropout(drop),nn.Linear(width,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x,base):return torch.exp(torch.clamp(self.net(x).squeeze(-1)+base,-8,5))
