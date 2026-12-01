import torch,numpy as np,pandas as pd
from torch import nn
import torch.nn.functional as F
from neural import Net,NeuralData
class Net5(Net):
 def __init__(self,cats):
  super().__init__(cats);self.eventemb=nn.Embedding(64,8);self.dec[0]=nn.Linear(128+40,128)
 def forward(self,z,c,df):
  e=torch.cat([emb(c[:,i]) for i,emb in enumerate(self.emb)],1);h=self.enc(torch.cat([z,e],1))
  ec=self.eventemb(df[:,:,14:17].long()).flatten(2);q=torch.cat([h[:,None,:].expand(-1,28,-1),df[:,:,:14],df[:,:,17:19],ec],2)
  return F.softplus(self.dec(q).squeeze(-1))
 def initialize(self,state):
  own=self.state_dict()
  for k,v in state.items():
   if k=='dec.0.weight':
    own[k].zero_();own[k][:,:142]=v
   else:own[k]=v
  self.load_state_dict(own)
class NeuralData5(NeuralData):
 def __init__(self,y,cats,cal,prices,device='cuda'):
  super().__init__(y,cats,cal,prices,device);self.ev=torch.tensor(pd.factorize(cal.event_name_1,sort=True)[0],device=device)
 def make(self,s,b):
  z,c,df,scale=super().make(s,b);t=b[:,None]+torch.arange(28,device=self.device);state=self.cats[s,4][:,None]
  ex=torch.stack([self.ev[t],self.ev[t-1],self.ev[(t+1).clamp(max=len(self.ev)-1)],self.snap[t-1,state],self.snap[(t+1).clamp(max=len(self.ev)-1),state]],2)
  return z,c,torch.cat([df,ex],2),scale
