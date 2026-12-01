import numpy as np,pandas as pd,torch
from torch import nn
import torch.nn.functional as F
class Net(nn.Module):
 def __init__(self,cats):
  super().__init__();sizes=[32,4,3,6,3];self.emb=nn.ModuleList([nn.Embedding(int(cats[:,i].max())+1,sizes[i]) for i in range(5)])
  self.enc=nn.Sequential(nn.Linear(112+26+5+sum(sizes),256),nn.ReLU(),nn.Dropout(.05),nn.Linear(256,128),nn.ReLU())
  self.dec=nn.Sequential(nn.Linear(128+14,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
 def forward(self,z,c,df):
  e=torch.cat([emb(c[:,i]) for i,emb in enumerate(self.emb)],1);h=self.enc(torch.cat([z,e],1));q=torch.cat([h[:,None,:].expand(-1,28,-1),df],2);return F.softplus(self.dec(q).squeeze(-1))
class NeuralData:
 def __init__(self,y,cats,cal,prices,device='cuda'):
  self.y=torch.tensor(y,device=device);self.cats=torch.tensor(cats.astype('int64'),device=device);self.prices=torch.tensor(prices,device=device)
  self.cs=F.pad(self.y.cumsum(1),(1,0));date=pd.to_datetime(cal.date)
  # Calendar: sin/cos weekday, month position, monthday, events and SNAP provided separately.
  dow=cal.wday.to_numpy();doy=date.dt.dayofyear.to_numpy();dom=date.dt.day.to_numpy()
  c=np.stack([np.sin(dow*2*np.pi/7),np.cos(dow*2*np.pi/7),np.sin(doy*2*np.pi/365.25),np.cos(doy*2*np.pi/365.25),dom/31,(cal.event_type_1=='Cultural').to_numpy(),(cal.event_type_1=='National').to_numpy(),(cal.event_type_1=='Religious').to_numpy(),(cal.event_type_1=='Sporting').to_numpy()],1).astype('float32')
  self.cf=torch.tensor(c,device=device);self.snap=torch.tensor(cal[['snap_CA','snap_TX','snap_WI']].to_numpy(dtype='float32'),device=device);self.device=device
 def make(self,s,b):
  y=self.y;cs=self.cs;dev=self.device
  def mean(w):return (cs[s,b]-cs[s,b-w])/w
  scale=mean(112)+.5
  hist=y[s[:,None],b[:,None]+torch.arange(-112,0,device=dev)]/scale[:,None]
  wh=y[s[:,None],b[:,None]+torch.arange(-182,0,device=dev)].reshape(-1,26,7).mean(2)/scale[:,None]
  sums=torch.stack([mean(w)/scale for w in [7,28,56,112,364]],1)
  z=torch.cat([hist,wh,sums],1).clamp(max=20)
  t=b[:,None]+torch.arange(28,device=dev);ss=s[:,None].expand(-1,28)
  annual=(cs[ss,t-364+7]-cs[ss,t-364-7])/14/scale[:,None]
  lag28=y[ss,t-28]/scale[:,None]
  # 14 decoder covariates
  pp=self.prices[ss,t]/self.prices[s,b-1].clamp(min=.01)[:,None]
  df=torch.cat([self.cf[t],self.snap[t,self.cats[s,4][:,None]][:,:,None],annual[:,:,None],lag28[:,:,None],pp[:,:,None],(torch.arange(28,device=dev)/28)[None,:,None].expand(len(s),-1,-1)],2)
  return z,self.cats[s],df,scale
 def predict(self,model,cut):
  model.eval();p=[]
  with torch.no_grad():
   for start in range(0,len(self.y),2048):
    s=torch.arange(start,min(start+2048,len(self.y)),device=self.device);b=torch.full_like(s,cut);z,c,d,scale=self.make(s,b);p.append((model(z,c,d)*scale[:,None]).cpu().numpy())
  return np.concatenate(p)
