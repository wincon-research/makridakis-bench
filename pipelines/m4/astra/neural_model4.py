import torch
from torch import nn
from neural_model import Net as BaseNet
class Net(nn.Module):
 def __init__(self,L,H,width=256):
  super().__init__();self.base=BaseNet(L,H,width)
 def forward(self,x):
  scale=x.abs().mean(1,keepdim=True).clamp_min(1e-5)
  z=torch.log1p(x.clamp_min(0)/scale)
  return torch.expm1(self.base(z).clamp(-1,5))*scale
