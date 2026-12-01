import numpy as np,torch
from torch import nn
from torch.nn import functional as F
PROBS=np.array([.0125,.035,.075,.14,.235,.35,.5,.65,.765,.86,.925,.965,.9875])
class QNet(nn.Module):
 def __init__(self,nf,nu,ne,w=96):
  super().__init__();self.embed=nn.Sequential(nn.Linear(nf,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.20),nn.Linear(w,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.16))
  self.ff=nn.Sequential(nn.Linear(w+nu+ne,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.2),nn.Linear(w,48),nn.LayerNorm(48),nn.SiLU())
  self.g=nn.Linear(w,ne);self.head=nn.Linear(48,len(PROBS));self.mod=nn.Linear(48,3)
  nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
  self.register_buffer('probs',torch.tensor(PROBS,dtype=torch.float))
  nd=torch.distributions.normal.Normal(0.,1.);z=nd.icdf(self.probs)
  self.register_buffer('steps',torch.diff(z))
 def forward(self,f,u,e):
  z=self.embed(f);g=self.g(z).softmax(-1);ep=(g[:,None,:]*e).sum(-1)
  v=self.ff(torch.cat([z[:,None,:].expand(-1,u.shape[1],-1),u,e],-1));q=self.head(v)
  mu=ep+q[:,:,0];sc=F.softplus(q[:,:,1:]+.6)*self.steps
  qq=torch.cat([mu[:,:,None],mu[:,:,None]+sc.cumsum(-1)],-1)-sc[:,:,:6].sum(-1,keepdim=True)
  return qq
def qpack(ds,ez,ext,dev='cuda'):
 F,U,A,D,S,I,T=ds;E,Z=ez
 B=E[:,:,[1,2,4,11,14,25,26,28,37,38]].mean(-1);y=(D+A-B)/S[:,None]
 xv=np.clip((E[:,:,::2]-B[:,:,None])/S[:,None,None],-12,12)
 z=Z[:,[0,2,7,11,13,14,22,25,37],:5]/S[:,None,None]
 # normalized histories and local out-of-sample error profiles; extra calendar and phase context
 f=np.concatenate([F,np.clip(z.reshape(len(z),-1),-8,8),ext[:,0,5:9]/np.array([7,1,1,1])],axis=-1)
 u=np.concatenate([U,ext[:,:,[1,2]], np.clip(ext[:,:,9:14]/S[:,None,None],-10,10)],axis=-1)
 return [torch.tensor(np.array(x),dtype=torch.float32,device=dev) for x in (f,u,xv,B,S[:,None],y,I,T)]
def predict_q(q,s,fraction,qprobs=PROBS):
 # tilted median inversion with fixed probability knots; integrate on bounded tails
 mass=np.diff(np.r_[0,(qprobs[:-1]+qprobs[1:])*.5,1]);w=mass[None,None,:]*np.exp(np.clip(-fraction*s[:,:,None]*q,-3.8,3.8))
 c=(w.cumsum(-1)-.5*w)/w.sum(-1,keepdims=True)
 k=np.minimum(q.shape[-1]-1,(c<.5).sum(-1,keepdims=True));km=np.maximum(k-1,0)
 v=lambda x,i:np.take_along_axis(x,i,axis=-1)[:,:,0]
 alpha=np.clip((.5-v(c,km))/(v(c,k)-v(c,km)+1e-12),0,1)
 return v(q,km)*(1-alpha)+v(q,k)*alpha
@torch.no_grad()
def qpred(net,ds,tilt):
 f,u,e,b,s,y,i,t=ds;q=net(f,u,e).cpu().numpy();ss=s.cpu().numpy()
 return np.exp(b.cpu().numpy()+np.clip(ss*predict_q(q,ss,1-tilt),-2.5,2.5))
def loadquant(path,dev='cpu'):
 ck=torch.load(path,map_location=dev);net=QNet(*ck['args']);net.load_state_dict(ck['state']);return net.to(dev).eval()
def train(fold,seed,tilt,epochs):
 from metafeat import mzdata
 from makeds import data
 from advtree import extra_rows
 from common import records,test_arrays,score
 from copy import deepcopy
 torch.manual_seed(seed);torch.set_num_threads(1);dev='cuda';rs=records();Y=test_arrays(rs,fold)
 def get(train):
  ds=data(fold,train);return qpack(ds,mzdata(fold,train),extra_rows(rs,ds[5],ds[6],ds[2].shape[1]),dev)
 ds=get(True);vs=get(False);f,u,e,b,s,y,idx,t=ds;idx=idx.long();mask=y.isfinite();y=y.nan_to_num();cfg=(f.shape[1],u.shape[-1],e.shape[-1],96)
 net=QNet(*cfg).to(dev);avg=deepcopy(net).eval();opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.03)
 wt=mask.float().sum(-1).clamp(min=1).sqrt()*t.sqrt()/torch.bincount(idx,minlength=len(rs)).clamp(min=1)[idx].float().pow(.86)
 for epoch in range(1,epochs+1):
  net.train();nstep=max(35,len(f)//360)
  ix=torch.multinomial(wt,nstep*256,replacement=True).view(nstep,256)
  for ids in ix:
   si=s[ids];target=y[ids];m=mask[ids];q=net(f[ids],u[ids],e[ids]);res=target[:,:,None]-q
   ww=torch.exp((-target*si*tilt).clamp(-2.5,2.8))*si.clamp(.004,1.).pow(.22)
   loss=torch.maximum(res*net.probs,res*(net.probs-1))
   loss=(loss.mean(-1)*ww*m).sum()/(ww*m).sum()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.2);opt.step()
   with torch.no_grad():torch._foreach_lerp_(list(avg.parameters()),list(net.parameters()),.006)
  if epoch in (4,8,16,27,45,epochs):
   name=f'quant{int(tilt*10)}_{seed}_{epoch}';p=qpred(avg,vs,tilt);print(name,fold,flush=True)
   if fold:score(p,Y,rs,True);np.save('/tmp/exp/'+name+f'_{fold}.npy',p)
   else:torch.save(dict(state=avg.cpu().state_dict(),args=cfg),'/tmp/exp/'+name+'.pt');avg.to(dev)
  if epoch in (15,30):
   for g in opt.param_groups:g['lr']*=.5
if __name__=='__main__':
 import sys
 train(int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]))
