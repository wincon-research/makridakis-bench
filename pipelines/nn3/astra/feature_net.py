import torch
from torch import nn
class FeatureNet(nn.Module):
 def __init__(self,d,width=128):
  super().__init__();self.net=nn.Sequential(nn.Linear(d,width),nn.ReLU(),nn.Dropout(.15),nn.Linear(width,width),nn.ReLU(),nn.Dropout(.15),nn.Linear(width,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x):return self.net(x).flatten()
