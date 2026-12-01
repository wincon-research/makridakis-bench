import numpy as np
import torch

class Net(torch.nn.Module):
 def __init__(self,horizon=15):
  super().__init__();self.gru=torch.nn.GRU(4,32,batch_first=True);self.head=torch.nn.Sequential(torch.nn.Linear(32+12,64),torch.nn.ReLU(),torch.nn.Linear(64,horizon))
  torch.nn.init.zeros_(self.head[-1].weight);torch.nn.init.zeros_(self.head[-1].bias)
 def forward(self,x,f,b):
  _,h=self.gru(x);return self.head(torch.cat([h[-1],f],1))+b

def feats(y,s,g,horizon=15):
 y=np.array(y);n=len(y);sc=np.mean(y[-s:]);z=np.log(y/sc);ix=np.arange(max(0,n-36),n);zz=z[-36:];dd=np.diff(zz,prepend=zz[0]);x=np.stack([zz,dd,np.sin(2*np.pi*ix/s),np.cos(2*np.pi*ix/s)],1);x=np.pad(x,((max(0,36-len(x)),0),(0,0)),mode='edge');k=min(n,2*s);slope=np.polyfit(np.arange(k),z[-k:],1)[0] if k>1 else 0;f=np.array([s/12,z[-1],np.mean(z[-3:]),np.std(z[-s:]),slope*s, np.log(n)/5]+[float(g==i) for i in range(6)]);tt=np.arange(n);sea=np.array([np.mean(z[np.where(tt%s==q)[0][-3:]]) if np.any(tt%s==q) else 0 for q in (n+np.arange(horizon))%s]);base=.5*sea+.5*np.clip(slope,-.05,.05)*(np.arange(1,horizon+1)+(min(n,s)-1)/2);return x,f,base,sc

def dataset(rows,groups,cuts):
 horizon=max(r["horizon"] for r in rows)
 X=[];F=[];B=[];Y=[];W=[]
 for r,end,g in zip(rows,cuts,groups):
  yy=np.array(r['y'][:end]);s=r['season_length'];h=r['horizon'];n0=len(X)
  for cut in range(max(16,s+2),end,2):
   hh=min(h,end-cut);x,f,b,sc=feats(yy[:cut],s,g,horizon);yt=np.zeros(horizon);yt[:hh]=np.log(yy[cut:cut+hh]/sc);wt=np.zeros(horizon);wt[:hh]=1/hh;X.append(x);F.append(f);B.append(b);Y.append(yt);W.append(wt)
  if len(X)>n0:
   for i in range(n0,len(X)):W[i]/=(len(X)-n0)
 X=np.array(X,np.float32);F=np.array(F,np.float32);B=np.array(B,np.float32);Y=np.array(Y,np.float32);W=np.array(W,np.float32);W*=len(W)/len(rows);return X,F,B,Y,W

def fit_predict_gru(rows,groups):
 torch.set_num_threads(1);device='cuda' if torch.cuda.is_available() else 'cpu';horizon=max(r['horizon'] for r in rows);cuts=[len(r['y']) for r in rows];X,F,B,Y,W=dataset(rows,groups,cuts);XX=[];FF=[];BB=[];scales=[]
 for r,g in zip(rows,groups):
  x,f,b,sc=feats(r['y'],r['season_length'],g,horizon);XX.append(x);FF.append(f);BB.append(b);scales.append(sc)
 fm=F.mean(0);fs=np.maximum(F.std(0),.1);xt=torch.tensor(X,device=device);ft=torch.tensor((F-fm)/fs,device=device);bt=torch.tensor(B,device=device);yt=torch.tensor(Y,device=device);wt=torch.tensor(W,device=device);vx=torch.tensor(np.array(XX,np.float32),device=device);vf=torch.tensor((np.array(FF,np.float32)-fm)/fs,device=device);vb=torch.tensor(np.array(BB,np.float32),device=device);torch.manual_seed(42);net=Net(horizon).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.03);ps={}
 for ep in range(150):
  ix=torch.randperm(len(X),device=device)
  for ii in ix.split(256):
   yp=net(xt[ii],ft[ii],bt[ii]);loss=(abs(torch.expm1(torch.clamp(yp-yt[ii],-5,5)))*wt[ii]).sum(1).mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
  if ep in [49,149]:
   with torch.no_grad():ps[f'gru_{ep+1}']=np.exp(net(vx,vf,vb).cpu().numpy())
 return [{k:v[i,:r['horizon']]*scales[i] for k,v in ps.items()} for i,r in enumerate(rows)]
