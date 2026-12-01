import numpy as np,torch,lightgbm as lgb
from ml_models import feature,dataset
from stats_models import regress
class DirectNet(torch.nn.Module):
 def __init__(self,d):
  super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(d,128),torch.nn.ReLU(),torch.nn.Linear(128,128),torch.nn.ReLU(),torch.nn.Linear(128,1))
 def forward(self,x):return self.net(x).squeeze(-1)
class ResidualNet(torch.nn.Module):
 def __init__(self,d,typ):
  super().__init__();self.net=torch.nn.Linear(d,1) if typ=='linear' else torch.nn.Sequential(torch.nn.Linear(d,64),torch.nn.Tanh(),torch.nn.Linear(64,64),torch.nn.Tanh(),torch.nn.Linear(64,1));layer=self.net if typ=='linear' else self.net[-1];torch.nn.init.zeros_(layer.weight);torch.nn.init.zeros_(layer.bias)
 def forward(self,x):return self.net(x).squeeze(-1)

def fit_predict(rows,groups,needed):
 torch.set_num_threads(1);device='cuda' if torch.cuda.is_available() else 'cpu';cuts=[len(r['y']) for r in rows];X,Y,W=dataset(rows,cuts,groups);XX=[];scales=[]
 for r,g in zip(rows,groups):
  x,sc=feature(r['y'],r['horizon'],r['season_length'],g);XX.extend(x);scales.extend([sc]*len(x))
 XX=np.array(XX,np.float32);scales=np.array(scales);preds={}
 for leaves in [7,15,31]:
  for obj in ['regression_l1','regression']:
   key=f'lgb_{leaves}_{obj}'
   if key not in needed:continue
   m=lgb.LGBMRegressor(n_estimators=550,num_leaves=leaves,learning_rate=.025,min_child_samples=60,reg_lambda=8,verbosity=-1,n_jobs=3,objective=obj);m.fit(X,Y,sample_weight=W*np.exp(-np.clip(Y,-2,2)));preds[key]=np.exp(np.clip(m.predict(XX),-8,8))*scales
 if any(k.startswith('nn_') for k in needed):
  mean=X.mean(0);std=np.maximum(X.std(0),.1);xt=torch.tensor((X-mean)/std,device=device);yt=torch.tensor(Y,device=device);wt=torch.tensor(W,device=device);vt=torch.tensor((XX-mean)/std,device=device)
  for wd in [.001,.03]:
   epochs=[e for e in [50,150,300,501] if f'nn_{wd}_{e}' in needed]
   if not epochs:continue
   torch.manual_seed(42);net=DirectNet(X.shape[1]).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=wd)
   for epoch in range(max(epochs)):
    ix=torch.randperm(len(X),device=device)
    for ii in ix.split(2048):
     yp=net(xt[ii]);loss=(torch.abs(torch.expm1(torch.clamp(yp-yt[ii],-5,5)))*wt[ii]).mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
    if epoch+1 in epochs:
     with torch.no_grad():preds[f'nn_{wd}_{epoch+1}']=np.exp(net(vt).cpu().numpy())*scales
 if any(k.startswith('res_') for k in needed):
  XB=[];YB=[];B=[];WB=[]
  for j,r in enumerate(rows):
   yy=np.array(r['y']);s=r['season_length'];h=r['horizon'];n0=len(YB)
   for cut in range(max(s+2,12),len(yy),2):
    hh=min(h,len(yy)-cut);x,sc=feature(yy[:cut],hh,s,groups[j]);base=np.log(regress(yy[:cut],hh,s,3*s,True,.9,True,2.)/sc);XB.extend(np.concatenate([x,base[:,None]],1));YB.extend(np.log(yy[cut:cut+hh]/sc));B.extend(base)
   WB.extend([1/max(1,len(YB)-n0)]*(len(YB)-n0))
  XB=np.array(XB,np.float32);YB=np.array(YB,np.float32);B=np.array(B,np.float32);WB=np.array(WB,np.float32);WB/=WB.mean();BB=[]
  for r in rows:BB.extend(np.log(regress(r['y'],r['horizon'],r['season_length'],3*r['season_length'],True,.9,True,2.)/np.mean(r['y'][-r['season_length']:])))
  BB=np.array(BB,np.float32);VB=np.concatenate([XX,BB[:,None]],1);mean=XB.mean(0);std=np.maximum(XB.std(0),.1);xt=torch.tensor((XB-mean)/std,device=device);yt=torch.tensor(YB,device=device);bt=torch.tensor(B,device=device);wt=torch.tensor(WB,device=device);vt=torch.tensor((VB-mean)/std,device=device)
  for typ in ['linear','mlp']:
   for wd in [.01,.2]:
    epochs=[e for e in [20,50,100,151] if f'res_{typ}_{wd}_{e}' in needed]
    if not epochs:continue
    for seed in [42,123,456]:
     torch.manual_seed(seed);net=ResidualNet(XB.shape[1],typ).to(device);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=wd)
     for ep in range(max(epochs)):
      ix=torch.randperm(len(XB),device=device)
      for ii in ix.split(2048):
       yp=net(xt[ii])+bt[ii];loss=(torch.abs(torch.expm1(torch.clamp(yp-yt[ii],-5,5)))*wt[ii]).mean();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
      if ep+1 in epochs:
       with torch.no_grad():p=np.exp(net(vt).cpu().numpy()+BB)*scales
       key=f'res_{typ}_{wd}_{ep+1}';preds[key]=preds.get(key,0)+p/3
 out=[];offset=0
 for r in rows:
  h=r['horizon'];out.append({k:v[offset:offset+h] for k,v in preds.items()});offset+=h
 return out
