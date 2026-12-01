from pricesig import *
class TNet(LNet):
 def __init__(self,dim,cards,width=136,dr=.17):
  super().__init__(dim,cards,width,dr);self.model[-1]=nn.Linear(width,6);nn.init.zeros_(self.model[-1].weight);nn.init.zeros_(self.model[-1].bias)
 def forward(self,x,sc,mu,on,cf):
  k=len(self.tabs);ix=x[:,:k].long();em=[e(ix[:,j].clamp(0,e.num_embeddings-1)) for j,e in enumerate(self.tabs)]
  if self.training:em[0]=em[0]*(torch.rand((len(x),1),device=x.device)>.45)/.55
  z=self.model(torch.cat([self.embs(torch.cat(em,1)),((x[:,k:]-self.mu)/self.sd).clamp(-6,6)],1))
  u=((mu*.6+sc*.4+.02)*cf)[:,None].log()+z[:,:3].clamp(-5.5,3.8)
  # The three heads fit data reweighted for increasingly persistent supply.
  q=torch.logit(.13+.81*on[:,None])+z[:,3:]+torch.tensor([0.,1.,2.15],device=z.device)
  return u,q
@torch.no_grad()
def parts(f,o,model):
 ps=[];model.eval()
 for s,ov,t in f.plan(o):
  u,q=model(*f.get(s,ov,t));ps.append(torch.stack([u.exp(),q.sigmoid()],-1).cpu().numpy())
 return np.concatenate(ps).reshape(f.n,28,3,2)
def loadnet(path):
 a=torch.load(path,map_location=dev,weights_only=False);net=TNet(*a['config']).to(dev);net.load_state_dict(a['state']);return net.eval()
def train(off,out,steps=9000,seed=312):
 torch.manual_seed(seed);torch.set_num_threads(1);torch.set_float32_matmul_precision('high');d=read('/task',True);cut=d.y.shape[1]-off;f=PriceFeats(d,cut);bs=4096;sz=bs*16
 x=f.get(*f.sample(sz,cut,365))[0];cfg=[x.shape[1],getcards(f),136,.17];net=TNet(*cfg).to(dev);net.mu.copy_(x[:,13:].mean(0));net.sd.copy_(x[:,13:].std(0).clamp_min(.05));ema=copy.deepcopy(net).requires_grad_(False)
 opt=torch.optim.AdamW(net.parameters(),lr=.0011,weight_decay=.04,fused=True)
 step=0;asm=cs(f.sm);vals=[cut+j*28 for j in range(min(3,off//28))];ms=[Metric(d,o) for o in vals];best=3
 print('tilt start',time.asctime(),flush=True)
 while step<steps:
  s,o,t=f.sample(sz,cut,365);vs=f.get(s,o,t);y=f.y[s,t];a=f.sm[s,t];w=(vs[1]+vs[2]*.25+.25)**(-.48)*(f.k[t]>=f.firstprice[s])
  abar=(asm[s,o+28]-asm[s,o])/28;end=(o+56).clamp_max(cut);aafter=(asm[s,end]-asm[s,o+28])/(end-o-28).clamp_min(1)
  av=.8*abar+.2*torch.where(end>o+28,aafter,abar);presence=(f.nz[s,o+28]-f.nz[s,o])>0
  tw=torch.stack([torch.ones_like(abar),((av-1)*2.8).exp(),((abar-1)*8.).exp()*(.24+.76*presence.float())],1)
  wk=t[:,None]-((t-o)%7)[:,None]+ten(np.arange(7));c=f.cf[f.grp[s,None],wk];yy=.58*y+.42*f.y[s[:,None],wk].mean(1)*vs[-1]/c.mean(1).clamp_min(.1);aa=.58*a+.42*(f.sm[s[:,None],wk]*c).sum(1)/c.sum(1)
  for st in range(0,len(s),bs):
   sl=slice(st,st+bs);u,q=net(*[v[sl] for v in vs]);wa=tw[sl];av=aa[sl,None];ya=yy[sl,None]
   # Conditional likelihoods on the same observations but under different assortment mixes.
   loss=(wa*(w[sl,None]*(av*u.exp()-ya*u+.46*(u.exp()*q.sigmoid()-ya*(u+F.logsigmoid(q))))+.82*F.binary_cross_entropy_with_logits(q,av.expand_as(q),reduction='none'))).mean()
   opt.param_groups[0]['lr']=.0012*min((step+1)/160,1)*(.09+.91*.5*(1+np.cos(np.pi*step/steps)))
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.6);opt.step();step+=1
   if step%5==0:torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),1-np.exp(-5/min(320,step/3)))
   if step%2500==0 or step==steps:
    print('tilt step',step,time.asctime(),flush=True);ss=[];pp=[]
    for oo,m in zip(vals,ms):
     p=parts(f,oo,ema);pp.append(p);v=p.prod(-1);sc=m.score(v[:,:,0]);ss.append(.4*sc+.6*np.mean([np.sqrt(((mt@v[:,:,0]-ac)**2).mean(1))@w0 for mt,w0,ac in m.m[-3:]]))
    if not vals or np.mean(ss)<best:
     if vals:best=np.mean(ss)
     torch.save({'config':cfg,'state':ema.state_dict()},out+'.pt')
     for oo,p in zip(vals,pp):np.save('/tmp/'+os.path.basename(out)+'_'+str(oo)+'.npy',p)
   if step>=steps:break
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],*[int(i) for i in sys.argv[3:]])
