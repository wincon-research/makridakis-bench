import numpy as np,torch
from torch import nn
from neural_models import pack
class BasisNet(nn.Module):
 def __init__(self,L,H,m,width=128,degree=2,drop=.1):
  super().__init__();self.L=L;self.H=H;self.m=m
  t=np.arange(1,H+1)/H; basis=[np.ones(H)]+[t**k for k in range(1,degree+1)]
  if m>1:
   for k in range(1,m//2+1):
    basis.append(np.sin(2*np.pi*np.arange(H)*k/m));basis.append(np.cos(2*np.pi*np.arange(H)*k/m))
  self.register_buffer('basis',torch.tensor(np.array(basis),dtype=torch.float32))
  self.net=nn.Sequential(nn.Linear(2*L+6,width),nn.ReLU(),nn.Dropout(drop),nn.Linear(width,width),nn.ReLU(),nn.Dropout(drop),nn.Linear(width,len(basis)))
 def forward(self,x,mask,cat):
  level=x[:,-1:];z=torch.cat([(x-level)*mask,mask,cat],1);return level+self.net(z)@self.basis

def basis_predict(records,models,device='cpu'):
 ans={}
 for freq,entries in models.items():
  rr=[(i,r) for i,r in enumerate(records) if r['frequency']==freq]
  if not rr:continue
  pp=[]
  for info in entries:
   model=BasisNet(info['L'],info['H'],info['m'],info['width'],info['degree'],info['drop']).to(device);model.load_state_dict(info['state']);model.eval()
   a=[pack(r['y'],info['L'],info['H'],r['category']) for i,r in rr];x,m,c,s=map(np.array,zip(*a))
   with torch.no_grad():pr=model(torch.tensor(x,device=device),torch.tensor(m,device=device),torch.tensor(c,device=device)).cpu().numpy()*s[:,None]
   pp.append(pr)
  avg=np.mean(pp,0)
  for j,(i,r) in enumerate(rr):ans[i]=np.maximum(avg[j,:r['horizon']],0)
 return ans
