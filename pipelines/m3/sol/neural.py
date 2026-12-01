import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import numpy as np,torch,torch.nn as nn,json,time,sys
from forecast import load
from features import FREQ,CATS
L=60;H=18

def prep(y,h,m,f,c):
 y=np.array(y,dtype=np.float32);n=len(y);scale=max(np.mean(np.abs(y[-max(8,2*m):])),1e-6);z=y/scale
 ctx=np.full(L,z[0],np.float32);ctx[-min(n,L):]=z[-L:];mask=np.zeros(L,np.float32);mask[-min(n,L):]=1
 snaive=np.resize(z[-m:],H)
 extra=np.r_[np.eye(4)[FREQ.get(f,3)],np.eye(6)[CATS.get(c,5)],np.log1p(n)/5,h/18,m/12,np.std(z[-min(n,L):]),np.mean(z[-min(n,L):]),snaive-z[-1]].astype(np.float32)
 return np.r_[ctx-z[-1],mask,extra,z[-1]].astype(np.float32),scale

class Net(nn.Module):
 def __init__(self,dim,width=256,blocks=4):
  super().__init__();self.blocks=nn.ModuleList()
  for _ in range(blocks):self.blocks.append(nn.Sequential(nn.Linear(dim,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,L+H)))
 def forward(self,x):
  back=x[:,:L];other=x[:,L:];p=x[:,-1:].expand(-1,H)
  for b in self.blocks:
   v=b(torch.cat([back,other],1));back=back-v[:,:L];p=p+v[:,L:]
  return p

def dataset(fold):
 rows=load('/task');X=[];Y=[];W=[];V=[];S=[];TY=[];starts=[];counts=[]
 for i,r in enumerate(rows):
  y=np.array(r['y'],np.float32);h=r['horizon'];end=max(1,len(y)-fold*h);m=r['season_length'];starts.append(len(X));count=0
  for cut in range(max(7,min(m,12)),end-h+1):
   x,s=prep(y[:cut],h,m,r['frequency'],r['category']);tar=np.full(H,np.nan,np.float32);tar[:h]=y[cut:cut+h]/s
   X.append(x);Y.append(tar);count+=1
  counts.append(count)
  v,s=prep(y[:end],h,m,r['frequency'],r['category']);V.append(v);S.append(s)
  ty=np.full(H,np.nan,np.float32)
  if fold>0 and len(y)-fold*h>=max(8,2*m):ty[:h]=y[end:end+h]/s
  TY.append(ty)
 return np.array(X),np.array(Y),np.array(V),np.array(S),np.array(TY),np.array(starts),np.array(counts)

def smape(p,y,floor=.1):
 mask=torch.isfinite(y);yy=torch.nan_to_num(y);err=200*(p-yy).abs()/(p.abs()+yy.abs()).clamp(min=floor)
 return (err*mask).sum(1)/mask.sum(1).clamp(min=1)

def predict(model,X,batch=1024):
 model.eval()
 with torch.no_grad():out=torch.cat([model(X[i:i+batch]).clamp(min=0) for i in range(0,len(X),batch)])
 return out

def run(fold,seed=42,steps=4000):
 torch.manual_seed(seed);np.random.seed(seed);torch.set_num_threads(1);device='cuda';t=time.time();path=f'/work/nn_data{fold}.npz'
 if os.path.exists(path):
  d=np.load(path);xx,yy,vv,ss,tt,starts,counts=[d[k] for k in ['x','y','v','s','t','starts','counts']]
 else:
  xx,yy,vv,ss,tt,starts,counts=dataset(fold);np.savez_compressed(path,x=xx,y=yy,v=vv,s=ss,t=tt,starts=starts,counts=counts)
 print('data',xx.shape,'secs',time.time()-t,flush=True)
 x=torch.tensor(xx,device=device);y=torch.tensor(yy,device=device);v=torch.tensor(vv,device=device);target=torch.tensor(tt,device=device);starts=torch.tensor(starts,device=device);counts=torch.tensor(counts,device=device)
 valid=torch.where(counts>0)[0];model=Net(x.shape[1]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
 best=1e9;history=[];rows=load('/task');freqs=np.array([FREQ.get(r['frequency'],3) for r in rows])
 for step in range(steps+1):
  if step%100==0:
   p=predict(model,v);err=smape(p,target,1e-8).cpu().numpy();err[~torch.isfinite(target).any(1).cpu().numpy()]=np.nan;score=np.nanmean(err);gs=[np.nanmean(err[freqs==f]) for f in range(4)];print(step,round(time.time()-t,1),score,gs,flush=True);history.append([step,float(score),list(map(float,gs))])
   if score<best and fold>0:
    best=score;torch.save({'state':model.state_dict(),'dim':x.shape[1]},f'/work/nn_{fold}_{seed}.pt');np.save(f'/work/nnpred_{fold}_{seed}.npy',p.cpu().numpy()*ss[:,None]);json.dump(history,open(f'/work/nn_history_{fold}_{seed}.json','w'))
   # Save selected fixed epochs to inspect overfitting and temporal stability.
   if step in [500,1000,2000,3000,4000,6000]:
    torch.save({'state':model.state_dict(),'dim':x.shape[1]},f'/work/nn_{fold}_{seed}_step{step}.pt');np.save(f'/work/nnpred_{fold}_{seed}_step{step}.npy',p.cpu().numpy()*ss[:,None])
  if step==steps:break
  model.train();idx=valid[torch.randint(len(valid),(512,),device=device)];idx=starts[idx]+(torch.rand(512,device=device)*counts[idx]).long()
  p=model(x[idx]);loss=smape(p,y[idx]).mean();opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
  # Gentle decay, preserving training duration comparisons.
  if step in [2000,3500,5000]:
   for g in opt.param_groups:g['lr']*=.4
 if fold==0:
  torch.save({'state':model.state_dict(),'dim':x.shape[1]},f'/work/nn_{fold}_{seed}.pt');np.save(f'/work/nnpred_{fold}_{seed}.npy',predict(model,v).cpu().numpy()*ss[:,None])
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 42,int(sys.argv[3]) if len(sys.argv)>3 else 4000)
