import numpy as np,torch
from torch import nn
CATS=['MICRO','MACRO','INDUSTRY','DEMOGRAPHIC','FINANCE','OTHER']
class Block(nn.Module):
 def __init__(self,L,H,width):
  super().__init__();self.net=nn.Sequential(nn.Linear(2*L+6,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU());self.out=nn.Linear(width,L+H)
 def forward(self,x):return self.out(self.net(x))
class Net(nn.Module):
 def __init__(self,L,H,width=256,blocks=3):
  super().__init__();self.L=L;self.H=H;self.blocks=nn.ModuleList([Block(L,H,width) for _ in range(blocks)])
 def forward(self,x,mask,cat):
  level=x[:,-1:];r=(x-level)*mask;out=level.repeat(1,self.H)
  for b in self.blocks:
   z=b(torch.cat([r,mask,cat],1));r=(r-z[:,:self.L])*mask;out=out+z[:,self.L:]
  return out

def pack(hist,L,H,cat):
 z=np.asarray(hist[-L:],np.float32);scale=max(np.mean(np.abs(z[-min(H,len(z)):])),1e-4)
 x=np.zeros(L,np.float32);mask=np.zeros(L,np.float32);x[-len(z):]=z/scale;mask[-len(z):]=1
 c=np.zeros(6,np.float32);c[CATS.index(cat)]=1
 return x,mask,c,scale

def neural_predict(records,models,device='cpu'):
 ans={}
 for freq,entries in models.items():
  rr=[(i,r) for i,r in enumerate(records) if r['frequency']==freq]
  if not rr:continue
  pp=[]
  for info in entries:
   model=Net(info['L'],info['H'],info['width'],info['blocks']).to(device);model.load_state_dict(info['state']);model.eval()
   a=[pack(r['y'],info['L'],info['H'],r['category']) for i,r in rr]
   with torch.no_grad():
    batches=[]
    for j in range(0,len(a),512):
     aa=a[j:j+512];x,m,c,s=map(np.array,zip(*aa));batches.append(model(torch.tensor(x,device=device),torch.tensor(m,device=device),torch.tensor(c,device=device)).cpu().numpy()*s[:,None])
   pp.append(np.concatenate(batches))
  avg=np.mean(pp,0)
  for j,(i,r) in enumerate(rr):ans[i]=np.maximum(avg[j,:r['horizon']],0)
 return ans
