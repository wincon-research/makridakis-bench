from features import *
from torch import nn
import sys,time
class Res(nn.Module):
 def __init__(self,n,dr):
  super().__init__(); self.block=nn.Sequential(nn.LayerNorm(n),nn.Linear(n,n*2),nn.SiLU(),nn.Dropout(dr),nn.Linear(n*2,n))
 def forward(self,x):return x+self.block(x)
class Model(nn.Module):
 def __init__(self,dim,cards,width=160,dr=.09):
  super().__init__();ds=[24,6,4,8,4,5,3,6,6,7,4,5,5]
  self.tabs=nn.ModuleList([nn.Embedding(n,m) for n,m in zip(cards,ds)])
  self.embs=nn.Dropout(dr)
  self.model=nn.Sequential(nn.Linear(sum(ds)+dim-len(cards),width),nn.SiLU(),Res(width,dr),Res(width,dr),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,1))
  nn.init.zeros_(self.model[-1].weight);nn.init.zeros_(self.model[-1].bias)
  self.register_buffer('mu',torch.zeros(dim-len(cards)));self.register_buffer('sd',torch.ones(dim-len(cards)))
 def forward(self,x,sc):
  k=len(self.tabs);ix=x[:,:k].long()
  cat=torch.cat([e(ix[:,j].clamp(0,e.num_embeddings-1)) for j,e in enumerate(self.tabs)],1)
  z=((x[:,k:]-self.mu)/self.sd).clamp(-7,7)
  return self.model(torch.cat([self.embs(cat),z],1)).view(-1).clamp(-8,3.5)+sc.log()
def getcards(f):
 return list(f.d.codes.max(axis=1)+1)+[7,2,13,32,int(max(f.ev[0].max(),f.ev[1].max()))+1]*0 + [7,2,13,32]+[int(max(f.ev[0].max(),f.ev[1].max()))+1]*4
def save(net,config,out):torch.save({'state':net.state_dict(),'config':config},out)
def loadnet(out):
 a=torch.load(out,map_location=dev,weights_only=False);net=Model(*a['config']).to(dev);net.load_state_dict(a['state']);return net.eval()
@torch.no_grad()
def predict(f,o,net):
 net.eval();p=[]
 for s,ov,t in f.plan(o,32768):
  x,sc=f.get(s,ov,t);p.append(net(x,sc).exp().cpu().numpy())
 return np.concatenate(p).reshape(f.n,-1)
def train(off,out,steps=8500,seed=410,power=45,earliest=380):
 torch.manual_seed(seed);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
 d=read('/task',True);f=Features(d);cut=f.T-off
 if earliest<0:earliest=max(240,cut+earliest)
 bs=4096;sz=bs*24
 s,o,t=f.sample(sz,cut,earliest);x,sc=f.get(s,o,t);cards=getcards(f)
 config=[x.shape[1],cards,160,.08]
 net=Model(*config).to(dev);net.mu.copy_(x[:,len(cards):].mean(0));net.sd.copy_(x[:,len(cards):].std(0).clamp_min(.04))
 opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.015,fused=dev=='cuda')
 step=0; val_orig=[cut+i*28 for i in range(min(3,off//28))]
 mets=[Metric(d,oo) for oo in val_orig] 
 bst=1e6;print('Start NN',config,time.asctime(),flush=True)
 while step<steps:
  net.train()
  s,o,t=f.sample(sz,cut,earliest);x,sc=f.get(s,o,t); y=f.y[s,t];w=(sc+.25)**(-power*.01)*(f.k[t]>=f.firstprice[s])
  for start in range(0,len(s),bs):
   sl=slice(start,start+bs)
   lr=.0016*(.10+.90*.5*(1+np.cos(np.pi*step/steps)))*min(1,(step+1)/100)
   opt.param_groups[0]['lr']=lr
   pred=net(x[sl],sc[sl]);loss=(w[sl]*(pred.exp()-y[sl]*pred)).mean()
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step();step+=1
   if step%1000==0 or step==steps:
    print('step',step,loss.item(),time.asctime(),flush=True)
    score=[];preds=[]
    for oo,m in zip(val_orig,mets):
     p=predict(f,oo,net);preds.append(p);score.append(m.score(p))
    if not score or np.mean(score)<bst:
     bst=np.mean(score) if score else 0; save(net,config,out+'.pt')
     for oo,p in zip(val_orig,preds):np.save('/tmp/'+os.path.basename(out)+'_'+str(oo)+'.npy',p)
    net.train()
   if step>=steps:break
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],*[int(i) for i in sys.argv[3:]])
