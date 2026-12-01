from pricesig import *
class RetailFeats(PriceFeats):
 def __init__(self,d,traincut=None):
  super().__init__(d,traincut);order,ix,w,ss=peers(d);I,S=order.shape;W=d.price.shape[1];self.wstart=ten(np.searchsorted(d.k,np.arange(W)))
  # Per-location nominal price consensus from historically price-matched product families.
  pp=d.price[order];cmp=np.zeros((I,S,W,4),np.float32)
  for k in range(ix.shape[1]):
   par=pp[ix[:,k]];pr0=np.zeros_like(par);pr0[:,:,1:]=par[:,:,1:]!=par[:,:,:-1]
   cmp[:,:,:,0]+=w[:,k,None,None]*(np.abs(par-pp)<.002)
   cmp[:,:,:,1]+=w[:,k,None,None]*np.log((pp+.05)/(par+.05)).clip(-2,2)
   cmp[:,:,:,2]+=w[:,k,None,None]*pr0;cmp[:,:,:,3]+=w[:,k,None,None]*((pr0>0)&(np.abs(par-pp)<.002))
  self.match=ten(cmp,dtype=torch.float16);del cmp
  A=sparse.csr_matrix((w.flatten(),(np.repeat(np.arange(I),ix.shape[1]),ix.flatten())),shape=(I,I))
  by=np.empty_like(d.y);aq=np.empty_like(d.y)
  for st in range(S):by[order[:,st]]=A@d.y[order[:,st]];aq[order[:,st]]=A@self.af_np[order[:,st]]
  self.fams=Series(ten(by));self.famaq=Series(ten(aq));del by,aq
  # Capacity at item level during previous selling spells
  g=self.ids[0];ys=self.groups[0][1];ag=self.a_groups[0][1]
  item=grouping(d,[0]);mat=gmat(item);iy=mat@d.y;real=iy>0;self.ilast=ten(np.maximum.accumulate(np.where(real,np.arange(1,self.T+1),0),axis=1),torch.int16)
 def get(self,s,o,t):
  x,sc,mu,on,cf=super().get(s,o,t);i=self.ids[0,s];j=self.ids[3,s];k=self.k[t];ko=self.k[o-1];end=self.k[(o+self.h-1).clamp_max(self.k.shape[0]-1)]
  v=[]
  for off in [-2,-1,0,1,2]:
   kk=(k+off).clamp_min(0).minimum(end)
   v.extend(self.match[i,j,kk].float().unbind(1))
  st=self.wstart[k];presales=self.bot.c[s,o]-self.bot.c[s,st.clamp_max(self.T)]
  v.extend([((o-st).clamp(0,7)/7).float(),torch.where(st<o,presales,0.).clamp_min(0).log1p()])
  # in-family historical momentum and latent supply views
  a0=self.fams.avg(s,o,56);bb=self.famaq.avg(s,o,56)
  for ln,dt in [(7,o),(28,o),(91,o),(364,o),(42,t-364+21),(56,o-364)]:
   a=self.fams.avg(s,dt,ln);b=self.famaq.avg(s,dt,ln);v.append(((a+.08)/(a0+.08)).log());v.append(b-bb)
  last=self.ilast[i,o-1].long()
  v.append((o-last).clamp_min(0).log1p());v.append(self.groups[0][1].avg(i,last,28).log1p())
  # indicative contiguous periods around price changes
  for dd in [1,2,3,4]:
   kk=(k+dd).minimum(end);v.append((self.price[s,kk]!=self.price[s,k]).float()*(kk>k))
  return torch.cat([x,torch.stack(v,1)],1),sc,mu,on,cf
class Retail(LNet):
 def __init__(self,dim,cards,width=160,dr=.17):
  super().__init__(dim,cards,width,dr);self.model[-1]=nn.Linear(width,5);nn.init.zeros_(self.model[-1].weight);nn.init.zeros_(self.model[-1].bias)
 def forward(self,x,sc,mu,on,cf):
  k=len(self.tabs);ix=x[:,:k].long();em=[e(ix[:,j].clamp(0,e.num_embeddings-1)) for j,e in enumerate(self.tabs)]
  if self.training:em[0]=em[0]*(torch.rand((len(x),1),device=x.device)>.40)/.60
  z=((x[:,k:]-self.mu)/self.sd).clamp(-7,7);v=self.model(torch.cat([self.embs(torch.cat(em,1)),z],1))
  u=((mu*.6+sc*.4+.02)*cf).log()+v[:,0].clamp(-6,4)
  q=torch.logit((.16+.79*on).clamp(.01,.99))+v[:,1]
  qwk=torch.logit((.15+.8*(1-torch.exp(-3.5*mu))*on).clamp(.01,.99))+v[:,3]
  uwk=((mu*.5+sc*.5+.17)*cf).log()+v[:,2].clamp(-6,4);reg=(sc*cf).log()+v[:,4].clamp(-6,4)
  return u,q,uwk,qwk,reg
@torch.no_grad()
def parts(f,o,net):
 net.eval();p=[]
 for s,ov,t in f.plan(o):
  v=f.get(s,ov,t);u,q,uw,qw,r=net(*v);qw=qw.sigmoid();kw=f.k[t];chg=f.price[s,kw]!=f.price[s,(kw-1).clamp_min(0)]
  past=f.wstart[kw]<ov;seen=(f.bot.c[s,ov]-f.bot.c[s,f.wstart[kw].clamp_max(f.T)])>0
  qw=torch.where(chg| (past&seen),.005*qw+.995,qw)
  p.append(torch.stack([u.exp(),q.sigmoid(),uw.exp()*qw,r.exp()],1).cpu().numpy())
 return np.concatenate(p).reshape(f.n,f.h,4)
def loadnet(path):
 a=torch.load(path,map_location=dev,weights_only=False);net=Retail(*a['config']).to(dev);net.load_state_dict(a['state']);return net.eval()
def train(off,out,steps=12000,seed=37,earliest=380,width=160):
 torch.manual_seed(seed);torch.set_num_threads(1);torch.set_float32_matmul_precision('high');d=read('/task',True);cut=d.y.shape[1]-off;f=RetailFeats(d,cut);bs=4096;sz=bs*16
 v=f.get(*f.sample(sz,cut,earliest));x=v[0];cfg=[x.shape[1],getcards(f),width,.16];net=Retail(*cfg).to(dev)
 net.mu.copy_(x[:,13:].mean(0));net.sd.copy_(x[:,13:].std(0).clamp_min(.05));ema=copy.deepcopy(net).requires_grad_(False)
 opt=torch.optim.AdamW(net.parameters(),lr=.0011,weight_decay=.03,fused=True)
 vals=[cut+j*28 for j in range(min(3,off//28))];ms=[Metric(d,o) for o in vals];best=2.;step=0
 pchange=F.pad(f.price[:,1:]!=f.price[:,:-1],(1,0));wh=f.wstart
 ix1=torch.nonzero(pchange & (wh>=earliest+35)&(wh<cut-36));ix2=torch.nonzero((f.ic[f.ids[0],:,3]>.05) & (wh>=earliest+35)&(wh<cut-36))
 print('retail start',time.asctime(),flush=True)
 while step<steps:
  s,o,t=f.sample(sz*3//4,cut,earliest);extra=[]
  for ix in [ix1,ix2]:
   pc=ix[torch.randint(len(ix),(sz//8,),device=dev)];tt=f.wstart[pc[:,1]]+torch.randint(7,(len(pc),),device=dev);oo=tt-(tt-f.T%7)%7-7*torch.randint(4,(len(pc),),device=dev);extra.append((pc[:,0],oo,tt))
  s,o,t=[torch.cat(z) for z in zip((s,o,t),*extra)]
  perm=torch.randperm(sz,device=dev);imp=torch.where(perm>=sz*3//4,.35,1.)
  s,o,t=s[perm],o[perm],t[perm];vs=f.get(s,o,t);y=f.y[s,t];a=f.sm[s,t];w=(vs[1]+vs[2]*.25+.25)**(-.51)*(f.k[t]>=f.firstprice[s])*imp
  st=f.wstart[f.k[t]];wk=(st[:,None]+ten(np.arange(7))).clamp_max(cut-1);cfw=f.cf[f.grp[s,None],wk];yw=f.y[s[:,None],wk].sum(1);pos=(yw>0).float()
  ys=.65*y+.35*yw/7*vs[-1]/cfw.mean(1).clamp_min(.25);aa=.65*a+.35*(f.sm[s[:,None],wk]*cfw).sum(1)/cfw.sum(1)
  for st0 in range(0,len(s),bs):
   sl=slice(st0,st0+bs);u,q,uw,qw,m=net(*[v[sl] for v in vs]);ya=ys[sl];av=aa[sl];po=pos[sl];ww=w[sl]
   loss=(ww*(av*u.exp()-ya*u+.24*(u.exp()*q.sigmoid()-ya*(u+F.logsigmoid(q)))+.70*(po*uw.exp()-ya*uw)+.32*(m.exp()-ya*m))).mean()+.63*(F.binary_cross_entropy_with_logits(q,av,reduction='none')*imp[sl]).mean()+.58*(F.binary_cross_entropy_with_logits(qw,po,reduction='none')*imp[sl]).mean()
   opt.param_groups[0]['lr']=.0011*min((step+1)/150,1)*(.09+.91*.5*(1+np.cos(np.pi*step/steps)))
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.7);opt.step();step+=1
   if step%5==0:torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),1-np.exp(-5/min(350,step/3)))
   if step%2200==0 or step==steps:
    print('retail step',step,time.asctime(),flush=True);scores=[];ps=[]
    for oo,met in zip(vals,ms):
     p=parts(f,oo,ema);ps.append(p);pp=.45*p[:,:,0]*p[:,:,1]+.45*p[:,:,2]+.1*p[:,:,3];score=met.score(pp)
     bot=np.mean([np.sqrt(((mt@pp-y0)**2).mean(1))@ww0 for mt,ww0,y0 in met.m[-3:]])
     scores.append(.18*score+.82*bot)
    if not scores or np.mean(scores)<best:
     if scores:best=np.mean(scores)
     torch.save({'state':ema.state_dict(),'config':cfg},out+'.pt')
     for oo,p in zip(vals,ps):np.save('/tmp/'+os.path.basename(out)+'_'+str(oo)+'.npy',p)
   if step>=steps:break
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],*[int(i) for i in sys.argv[3:]])
