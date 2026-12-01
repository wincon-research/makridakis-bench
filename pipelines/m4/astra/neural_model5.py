import torch
from torch import nn
import torch.nn.functional as F
class Net(nn.Module):
 def __init__(self,L,H,width=64):
  super().__init__();self.L=L;self.H=H;self.patch=8;self.stride=4;self.N=(L+3)//4
  self.proj=nn.Linear(8,64);self.pos=nn.Parameter(torch.randn(1,self.N,64)*.01)
  layer=nn.TransformerEncoderLayer(64,4,128,dropout=.1,batch_first=True,norm_first=True)
  self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
  self.head=nn.Sequential(nn.Flatten(),nn.Linear(self.N*64,256),nn.ReLU(),nn.Dropout(.1),nn.Linear(256,H))
  nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
 def forward(self,x):
  mean=x.mean(1,keepdim=True);scale=x.std(1,keepdim=True).clamp_min(x.abs().mean(1,keepdim=True)*.03+1e-5)
  z=(x-mean)/scale;last=z[:,-1:];pad=(self.N-1)*4+8-self.L
  z=F.pad(z,(pad,0),mode='replicate').unfold(1,8,4)
  z=self.proj(z)+self.pos;z=self.encoder(z)
  return (self.head(z)+last)*scale+mean
