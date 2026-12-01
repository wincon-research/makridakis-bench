from neural import *
from aggregate import adjust,fitagg
class Supply(Features):
 def __init__(self,d):
  super().__init__(d); self.act=[]
  for k in [7,28]:
   act=(self.nz[:,1:]-F.pad(self.nz[:,:1-k or None],(k-1,0))[:,:self.T]>0) if False else ((torch.arange(1,self.T+1,device=dev)[None,:]-self.last.long())<k)&(self.last>0)
   self.act.append(cs(act.float()))
  self.instgrp=[]
  for cols in [[0],[3,1]]:
   g=grouping(d,cols);gg=ten(g,torch.long);N=ten(np.bincount(g),torch.float32)
   # store/group active-members average across day
   a=self.act[0][:,1:]-self.act[0][:,:-1]
   v=torch.zeros((len(N),self.T),device=dev).index_add_(0,gg,a)/N[:,None]
   self.instgrp.append((gg,Series(v)))
 def get(self,s,o,t):
  x,sc=super().get(s,o,t);z=[x]
  v=[];last=self.last[s,o-1].long()
  for l in [7,28,91]:
   v.append(self.bot.avg(s,last,l).log1p())
  for a in self.act:
   for l in [28,91,364]:
    den=(a[s,o]-a[s,(o-l).clamp_min(0)])/l
    v.extend([den,(self.bot.avg(s,o,l)/(den+.04)).log1p()])
  for g,ser in self.instgrp:
   i=g[s]
   for l in [1,28,91,364]:
    v.append(ser.avg(i,o,l))
  # two-year seasonality & weekly coarse shape
  for k in [1,2,3,4]:
   v.append(self.bot.avg(s,o,91,k*91).log1p())
  z.append(torch.stack(v,1));return torch.cat(z,1),sc
class Hurdle(Model):
 def __init__(self,dim,cards,width=192,dr=.12):
  super().__init__(dim,cards,width,dr);self.model[-1]=nn.Linear(width,9)
  nn.init.zeros_(self.model[-1].bias);nn.init.normal_(self.model[-1].weight,std=.01)
 def forward(self,x,sc):
  k=len(self.tabs);ix=x[:,:k].long();cat=torch.cat([e(ix[:,j].clamp(0,e.num_embeddings-1)) for j,e in enumerate(self.tabs)],1)
  z=((x[:,k:]-self.mu)/self.sd).clamp(-7,7)
  v=self.model(torch.cat([self.embs(cat),z],1));return v[:,:5],v[:,5:].clamp(-8,4)+sc[:,None].log()
@torch.no_grad()
def probs(f,o,net):
 net.eval();p=[];a=[]
 for s,ov,t in f.plan(o):
  x,sc=f.get(s,ov,t);lgt,ly=net(x,sc);p.append(lgt.softmax(1).cpu().numpy());a.append(ly.exp().cpu().numpy())
 return np.concatenate(p).reshape(f.n,f.h,5).mean(1),np.concatenate(a).reshape(f.n,f.h,4)
def loadnet(path):
 a=torch.load(path,map_location=dev,weights_only=False);net=Hurdle(*a['config']).to(dev);net.load_state_dict(a['state']);return net.eval()
def plain(p,a):return (a*p[:,None,1:]).sum(-1)
def train(off,out,steps=16500,seed=569,earliest=380):
 torch.manual_seed(seed);torch.set_num_threads(1);torch.set_float32_matmul_precision('high');d=read('/task',True);f=Supply(d);cut=f.T-off
 bs=4096;sz=bs*24;config=[f.get(*f.sample(sz,cut,earliest))[0].shape[1],getcards(f),192,.12];net=Hurdle(*config).to(dev)
 x=f.get(*f.sample(sz,cut,earliest))[0][:,13:];net.mu.copy_(x.mean(0));net.sd.copy_(x.std(0).clamp_min(.045))
 opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.018,fused=True)
 vals=[cut+j*28 for j in range(min(off//28,3))];ms=[Metric(d,o) for o in vals]
 bscore=2.;step=0;print('hurdle start',time.asctime(),flush=True)
 while step<steps:
  net.train();s,o,t=f.sample(sz,cut,earliest);x,sc=f.get(s,o,t);y=f.y[s,t]
  counts=torch.stack([f.nz[s,o+(j+1)*7]-f.nz[s,o+j*7] for j in range(4)],1);k=(counts>0).sum(1);w=(sc+.25)**(-.48)*(f.k[t]>=f.firstprice[s])
  for start in range(0,len(s),bs):
   sl=slice(start,start+bs);ys=y[sl];ks=k[sl];ww=w[sl]
   lgt,ly=net(x[sl],sc[sl]);pick=ly.gather(1,(ks[:,None]-1).clamp_min(0)).squeeze(1);pp=(lgt.softmax(1)[:,1:]*ly.exp()).sum(1)+.00001
   loss=((ks>0)*ww*(pick.exp()-ys*pick)).mean()+.34*(ww*(pp-ys*pp.log())).mean()+.70*F.cross_entropy(lgt,ks)
   opt.param_groups[0]['lr']=.0014*(.07+.93*.5*(1+np.cos(np.pi*step/steps)))*min(1,(step+1)/120)
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step();step+=1
   if step%2500==0 or step==steps:
    print(step,time.asctime(),flush=True);scores=[];outs=[]
    for oo,m in zip(vals,ms):
     p,a=probs(f,oo,net);pr=plain(p,a)
     score=m.score(pr)
     # Select a model by item-level and full-hierarchy errors.
     bot=np.mean([np.sqrt(np.square(mat@pr-a0).mean(axis=1))@w0 for mat,w0,a0 in m.m[-3:]])
     scores.append(.12*score+.88*bot);outs.append((p,a))
    if not scores or np.mean(scores)<bscore:
     if scores:bscore=np.mean(scores)
     torch.save({'state':net.state_dict(),'config':config},out+'.pt')
     for oo,(p,a) in zip(vals,outs):np.savez('/tmp/'+os.path.basename(out)+'_'+str(oo)+'.npz',p=p,a=a)
    net.train()
   if step>=steps:break
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],*[int(i) for i in sys.argv[3:]])
