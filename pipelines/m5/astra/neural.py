import os,json,numpy as np,torch
from torch import nn

def transform(x,names):
 ids=x[:,:5].astype('int64');x=x[:,5:].copy();ns=names[5:];base=.5*x[:,ns.index('mean28')]+.5*x[:,ns.index('mean56')];norm=np.maximum(base,.2)
 for j,k in enumerate(ns):
  if k.startswith(('mean','cutlag','tlag','targetmean','dowmean','yearmean')):x[:,j]=np.log1p(x[:,j]/norm)
  elif k.startswith('group') and 'mean' in k:
   prefix=k.split('mean')[0];x[:,j]=np.log1p(x[:,j]/np.maximum(x[:,ns.index(prefix+'mean56')],1))
  elif k.startswith('group'):x[:,j]=np.log1p(x[:,j])
  elif k=='time':x[:,j]=(x[:,j]-1000)/1000
  elif k=='horizon':x[:,j]/=28
  elif k.startswith('cal'):x[:,j]/=max(1,[7,31,12,366,6,53,1,1,1,32,8,5,5][int(k[3:])])
  elif k.startswith('price'):x[:,j]=np.log1p(x[:,j])
 x=np.concatenate([x,np.log1p(base[:,None])],1);return ids,np.nan_to_num(x).astype('float32'),np.maximum(base,.03).astype('float32')
class Net(nn.Module):
 def __init__(self,nfeat,cards):
  super().__init__();dims=[16,4,3,5,3];self.emb=nn.ModuleList([nn.Embedding(c,d) for c,d in zip(cards,dims)]);self.mlp=nn.Sequential(nn.Linear(nfeat+sum(dims),256),nn.ReLU(),nn.Dropout(.1),nn.Linear(256,128),nn.ReLU(),nn.Dropout(.05),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
  nn.init.zeros_(self.mlp[-1].weight);nn.init.zeros_(self.mlp[-1].bias)
 def forward(self,x,ids,b):
  out=self.mlp(torch.cat([x]+[e(ids[:,j]) for j,e in enumerate(self.emb)],1)).squeeze(1)
  return b*torch.exp(out.clamp(-5,4))
def predict(net,xx,device='cuda'):
 ids,x,b=xx;out=[];net.eval()
 with torch.no_grad():
  for st in range(0,len(x),16384):
   sl=slice(st,st+16384);out.append(net(torch.as_tensor(x[sl],device=device),torch.as_tensor(ids[sl],device=device),torch.as_tensor(b[sl],device=device)).cpu().numpy())
 return np.concatenate(out)
if __name__=='__main__':
 import time
 from data import load,Metric
 torch.set_num_threads(2);torch.manual_seed(123);np.random.seed(123)
 names=json.load(open('/work/features.json'));raw=np.load('/tmp/research/xtrain.npy');ids,x,b=transform(raw,names);cards=(raw[:,:5].max(0).astype(int)+1).tolist();del raw
 yy=np.load('/tmp/research/ytrain.npy');val=transform(np.load('/tmp/research/xval.npy'),names);y,m,c,p=load(cache=True);metric=Metric(y,m,p,y.shape[1]-28)
 net=Net(x.shape[1],cards).cuda();optim=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
 xt=torch.tensor(x,device='cuda');it=torch.tensor(ids,device='cuda');bt=torch.tensor(b,device='cuda');yt=torch.tensor(yy,device='cuda');del x,ids,b
 best=100;st=time.time()
 for epoch in range(18):
  net.train();order=torch.randperm(len(xt),device='cuda');ls=0
  for ix in order.split(8192):
   pred=net(xt[ix],it[ix],bt[ix]);loss=((pred-yt[ix]*torch.log(pred+1e-6))/torch.sqrt(bt[ix]+.5)).mean()
   optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),10);optim.step();ls+=loss.item()
  pred=predict(net,val).reshape(len(y),28);score=metric.score(pred);print(epoch,score,'loss',ls,'time',time.time()-st,flush=True)
  if score<best:
   best=score;torch.save({'state':net.state_dict(),'nfeat':xt.shape[1],'cards':cards,'epoch':epoch},'/work/nn.pt');np.save('/work/nn_val.npy',pred);json.dump({'score':score,'epoch':epoch},open('/work/nn_result.json','w'))
  if epoch==7:
   for g in optim.param_groups:g['lr']=.0003
