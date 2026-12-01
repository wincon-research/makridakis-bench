import numpy as np,torch
from torch import nn
from lgb_features import features,FREQ
class TabNet(nn.Module):
 def __init__(self,D,width=128,drop=.1):
  super().__init__();self.net=nn.Sequential(nn.Linear(D,width),nn.ReLU(),nn.Dropout(drop),nn.Linear(width,width),nn.ReLU(),nn.Dropout(drop),nn.Linear(width,1))
 def forward(self,x,skip):return skip+self.net(x).squeeze(-1)
def transform(X,mu=None,sd=None):
 X=X.copy();X=np.concatenate([X,np.eye(4)[X[:,2].astype(int)],np.eye(6)[X[:,3].astype(int)]],1);skip=np.log(np.maximum(X[:,5],.001))
 X=np.nan_to_num(X,nan=0,posinf=0,neginf=0)
 if mu is None:mu=np.mean(X,0);sd=np.std(X,0)+.01
 X=np.clip((X-mu)/sd,-6,6).astype(np.float32)
 return X,skip.astype(np.float32),mu,sd

def tab_predict(records,info):
 out={};model=TabNet(info['D'],info['width'],info['drop']);
 for f in FREQ:
  rr=[(i,r) for i,r in enumerate(records) if r['frequency']==f]
  if not rr:continue
  xx=[];ss=[]
  for i,r in rr:
   x,s=features(r['y'],r['horizon'],r['season_length'],r['category'],f);xx.append(x);ss.extend([s]*r['horizon'])
  xx,skip,_,_=transform(np.concatenate(xx),info['mu'],info['sd']);model.load_state_dict(info['state'][f]);model.eval()
  with torch.no_grad():pr=np.exp(np.clip(model(torch.tensor(xx),torch.tensor(skip)).numpy(),-10,10))*ss
  off=0
  for i,r in rr:out[i]=pr[off:off+r['horizon']];off+=r['horizon']
 return out
