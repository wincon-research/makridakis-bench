import torch
from torch import nn
class RNNNet(nn.Module):
 def __init__(self,kind=0):
  super().__init__();self.kind=kind
  self.rnn=nn.GRU(2,32,batch_first=True) if kind==0 else nn.LSTM(2,32,batch_first=True)
  self.layers=nn.Sequential(nn.Linear(61,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,18))
  nn.init.zeros_(self.layers[-1].weight);nn.init.zeros_(self.layers[-1].bias)
 def forward(self,x):
  seq=torch.stack([x[:,:48].flip(1),x[:,48:96].flip(1)],dim=2);o,_=self.rnn(seq)
  p=self.layers(torch.cat([o[:,-1],x[:,96:]],dim=1))
  return p+.5*x[:,96:114]
