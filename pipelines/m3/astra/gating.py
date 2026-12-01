import numpy as np,torch
from torch import nn
from lgb_features import features,CATS,FREQ
class Gate(nn.Module):
 def __init__(self,D,K,width=16):
  super().__init__();self.net=nn.Sequential(nn.Linear(D,width),nn.Tanh(),nn.Linear(width,K));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x,prior):return torch.softmax(self.net(x)+prior,1)
def gate_features(r,p):
 h=r['horizon'];xx,s=features(r['y'],h,r['season_length'],r['category'],r['frequency']);xx=xx[0]
 # summary statistics, not individual lags, followed by expert disagreement.
 z=np.concatenate([xx[:10],xx[46:105],p[:,0]/s,p[:,-1]/s,np.eye(4)[FREQ.index(r['frequency'])],np.eye(6)[CATS.index(r['category'])]])
 return np.nan_to_num(z,nan=0,posinf=10,neginf=-10),s

class HorizonGate(nn.Module):
 def __init__(self,D,K,width=16):
  super().__init__();self.K=K;self.net=nn.Sequential(nn.Linear(D,width),nn.Tanh(),nn.Linear(width,2*K));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x,prior,h):
  coef=self.net(x);t=(torch.arange(18,device=x.device,dtype=x.dtype)[None,:]+.5)/h[:,None]-.5
  logits=coef[:,:self.K,None]+coef[:,self.K:,None]*t[:,None,:]+prior[:,:,None]
  return torch.softmax(logits,1)

class CalGate(nn.Module):
 def __init__(self,D,K,width=16):
  super().__init__();self.K=K;self.net=nn.Sequential(nn.Linear(D,width),nn.Tanh(),nn.Linear(width,2*K+2));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x,prior,h):
  coef=self.net(x);t=(torch.arange(18,device=x.device,dtype=x.dtype)[None,:]+.5)/h[:,None]-.5
  logits=coef[:,:self.K,None]+coef[:,self.K:2*self.K,None]*t[:,None,:]+prior[:,:,None]
  calibration=torch.exp(.15*torch.tanh(coef[:,-2:-1]+coef[:,-1:]*t))
  return torch.softmax(logits,1)*calibration[:,None,:]
