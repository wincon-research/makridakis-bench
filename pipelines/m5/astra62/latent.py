from hurdle import Supply
from neural import *
from inventory import filt,smooth
from calfeatures import allfactors
import copy
class LatentFeats(Supply):
 def __init__(self,d,traincut=None):
  super().__init__(d);self.af_np,m=filt(d);self.af=ten(self.af_np);self.mu=ten(m);del m
  self.ac=Series(self.af);self.a_groups=[]
  for cols in [[0],[3,1]]:
   g=grouping(d,cols);mat=gmat(g);cnt=np.asarray(mat.sum(1));a=np.asarray(mat@self.af_np/cnt)
   self.a_groups.append((ten(g,torch.long),Series(ten(a))))
  self.grp=ten(grouping(d,[3,1]),torch.long)
  self.cf=ten(allfactors(d));self.priv=Series(self.y/self.cf[self.grp,:self.T].clamp_min(.2))
  if traincut is not None:
   self.sm=ten(smooth(np.ascontiguousarray(self.af_np[:,:traincut]),1/125,1/40))
 def get(self,s,o,t):
  x,sc=super().get(s,o,t);cf=self.cf[self.grp[s],t]
  mu=self.mu[s,o-1];on=self.af[s,o-1];v=[on,mu.log1p(),cf.log()]
  for l in [7,28,56,91,182,364]:
   a=self.ac.avg(s,o,l);adj=self.priv.avg(s,o,l);v.extend([a,(adj/(a+.09)).log1p()])
  for k,(g,ser) in enumerate(self.a_groups):
   for l in [1,28,91,364]:v.append(ser.avg(g[s],o,l))
   iser=self.groups[2 if k else 0][1]
   for year in [364,728]:
    a=ser.avg(g[s],t-year+28,56);p=iser.avg(g[s],t-year+28,56);a0=ser.avg(g[s],o-year,56);p0=iser.avg(g[s],o-year,56)
    v.append(((p/(a+.08)+.12)/(p0/(a0+.08)+.12)).log())
  return torch.cat([x,torch.stack(v,1)],1),sc,mu,on,cf
class LNet(Model):
 def __init__(self,dim,cards,width=144,dr=.14):
  super().__init__(dim,cards,width,dr);self.model[-1]=nn.Linear(width,3);nn.init.zeros_(self.model[-1].weight);nn.init.zeros_(self.model[-1].bias)
 def forward(self,x,sc,mu,on,cf):
  k=len(self.tabs);ix=x[:,:k].long()
  emb=torch.cat([e(ix[:,j].clamp(0,e.num_embeddings-1)) for j,e in enumerate(self.tabs)],1)
  z=((x[:,k:]-self.mu)/self.sd).clamp(-7,7);v=self.model(torch.cat([self.embs(emb),z],1))
  # Unconstrained intrinsic demand + probability that the SKU will be available
  lograte=((mu*.52+sc*.48+.03)*cf).log()+v[:,0].clamp(-6,4)
  logit=torch.logit((.18+.77*on).clamp(.01,.99))+v[:,1]
  direct=(sc*cf).log()+v[:,2].clamp(-7,3.5)
  return lograte,logit,direct
@torch.no_grad()
def parts(f,o,net):
 net.eval();p=[]
 for s,ov,t in f.plan(o):
  v=f.get(s,ov,t);u,q,r=net(*v);p.append(torch.stack([u.exp(),q.sigmoid(),r.exp()],1).cpu().numpy())
 return np.concatenate(p).reshape(f.n,f.h,3)
def loadnet(path):
 a=torch.load(path,map_location=dev,weights_only=False);net=LNet(*a['config']).to(dev);net.load_state_dict(a['state']);return net.eval()
def train(off,out,steps=14500,seed=68,earliest=420,width=160):
 torch.manual_seed(seed);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
 d=read('/task',True);cut=d.y.shape[1]-off;f=LatentFeats(d,cut);bs=4096;sz=bs*18
 v=f.get(*f.sample(sz,cut,earliest));x=v[0];cfg=[x.shape[1],getcards(f),width,.15]
 net=LNet(*cfg).to(dev);net.mu.copy_(x[:,13:].mean(0));net.sd.copy_(x[:,13:].std(0).clamp_min(.045))
 ema=copy.deepcopy(net).requires_grad_(False);opt=torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.03,fused=True)
 vals=[cut+j*28 for j in range(min(3,off//28))];ms=[Metric(d,o) for o in vals];best=2.;step=0
 print('latent start',time.asctime(),flush=True)
 while step<steps:
  s,o,t=f.sample(sz,cut,earliest);vs=f.get(s,o,t);y=f.y[s,t];a=f.sm[s,t];w=(vs[1]+vs[2]*.2+.25)**(-.50)*(f.k[t]>=f.firstprice[s])
  for st in range(0,len(s),bs):
   sl=slice(st,st+bs);u,q,m=net(*[v[sl] for v in vs]);ys=y[sl];aa=a[sl];ww=w[sl];p0=u.exp()*q.sigmoid()
   loss=(ww*(aa*u.exp()-ys*u+.35*(p0-ys*(u+F.logsigmoid(q)))+.65*(m.exp()-ys*m))).mean()+.8*F.binary_cross_entropy_with_logits(q,aa)
   opt.param_groups[0]['lr']=.00115*min((step+1)/150,1)*(.09+.91*.5*(1+np.cos(np.pi*step/steps)))
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.7);opt.step();step+=1
   if step%5==0:torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),1-np.exp(-5/min(350,step/3)))
   if step%2500==0 or step==steps:
    print(step,time.asctime(),flush=True);scores=[];ps=[]
    for oo,met in zip(vals,ms):
     p=parts(f,oo,ema);ps.append(p);pp=.7*p[:,:,0]*p[:,:,1]+.3*p[:,:,2];score=met.score(pp)
     bot=np.mean([np.sqrt(((mt@pp-y0)**2).mean(1))@ww0 for mt,ww0,y0 in met.m[-3:]])
     scores.append(.30*score+.70*bot)
    if not scores or np.mean(scores)<best:
     if scores:best=np.mean(scores)
     torch.save({'state':ema.state_dict(),'config':cfg},out+'.pt')
     for oo,p in zip(vals,ps):np.save('/tmp/'+os.path.basename(out)+'_'+str(oo)+'.npy',p)
   if step>=steps:break
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],*[int(i) for i in sys.argv[3:]])
