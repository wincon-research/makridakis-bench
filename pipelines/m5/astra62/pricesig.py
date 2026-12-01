from latent import *
from scipy import sparse
def peers(d):
 ids=d.codes[0];store=d.codes[3];I,S=ids.max()+1,store.max()+1;order=np.empty((I,S),int);order[ids,store]=np.arange(len(ids))
 # Pairwise product-family similarity from price matches across store-weeks.
 p0=np.rint(100*d.price[order,:,] if False else 100*d.price[order]).astype(np.int32)
 p=p0[:,:,::3].reshape(I,-1);mx=int(p.max()+1);L=p.shape[1];row,col=np.where(p>0);keys=col.astype(np.int64)*mx+p[row,col];keys=np.unique(keys,return_inverse=True)[1]
 H=sparse.csr_matrix((np.ones(len(keys),np.float32),(row,keys)),shape=(I,keys.max()+1));sim=(H@H.T).toarray()
 ac=(p>0).astype(np.float32);sim/=np.maximum(ac@ac.T,80)
 dep=d.codes[1,order[:,0]];sim[dep[:,None]!=dep[None,:]]=0.;np.fill_diagonal(sim,0)
 k=min(12,I-1);ix=np.argpartition(-sim,k,axis=1)[:,:k];w=np.take_along_axis(sim,ix,1)**4+.00001
 return order,ix,w/w.sum(1,keepdims=True),np.max(sim,axis=1)
class PriceFeats(LatentFeats):
 def __init__(self,d,traincut=None):
  super().__init__(d,traincut);order,ix,w,sim=peers(d);I,S=order.shape;ids=self.ids[0];st=self.ids[3];self.sim=ten(sim);self.order=ten(order);p=self.price[self.order];W=p.shape[-1]
  # current item price distribution across stores: stale prices and repricings can proxy restocking.
  a=torch.where(p>0,p,float('nan'));med=torch.nanmedian(a,dim=1).values.nan_to_num(.0);mn=a.nan_to_num(1e6).amin(1);mn=mn.masked_fill(mn>1e5,0);mx=p.amax(1)
  diff=F.pad(torch.diff(p,dim=2),(1,0));c=(diff.abs()>.001);ci=c.float().mean(1);idx=torch.arange(W,device=dev).long()
  def since(change):return (idx-torch.cummax(change.long()*idx,dim=-1)[0]).to(torch.int16)
  self.lastchg=since(c);self.lastrise=since(diff>.001);self.lastfall=since(diff<-.001);self.delt=torch.log((p+.05)/(F.pad(p[:,:,:-1],(1,0))+.05)).clamp(-3,3)
  self.ic=torch.stack([med,mn,mx,ci, (diff>.001).float().mean(1),(diff<-.001).float().mean(1),p.std(1)/(.1+med),((p-med[:,None,:]).abs()<.001).float().mean(1)],dim=-1)
  self.schg=cs(ci);self.sp=cs(med);self.dateidx=idx
  # Price trajectory peer demand, available across all stores as a more stable seasonal signal.
  mat=gmat(d.codes[0]);u=np.asarray(mat@d.y)/S
  A=sparse.csr_matrix((w.flatten(),(np.repeat(np.arange(I),ix.shape[1]),ix.flatten())),shape=(I,I))
  self.ps=Series(ten(np.asarray(A@u,dtype=np.float32)));self.pa=Series(ten(np.asarray(A@(mat@self.af_np/S),dtype=np.float32)))
  self.pc=ten(np.asarray(A@ci.cpu().numpy(),dtype=np.float32))
 def get(self,s,o,t):
  x,sc,mu,on,cf=super().get(s,o,t);i=self.ids[0,s];j=self.ids[3,s];k=self.k[t];ko=self.k[o-1];p=self.price[s,k]
  v=[];a=self.ic[i,k];v.extend([torch.log((p+.05)/(a[:,u]+.05)).clamp(-3,3) for u in range(3)])
  v.extend(a[:,3:].unbind(1));v.extend([self.lastchg[i,j,k].float().log1p(),self.lastrise[i,j,k].float().log1p(),self.lastfall[i,j,k].float().log1p()])
  last=k-self.lastchg[i,j,k].long();v.append(self.delt[i,j,last]);end=self.k[(o+self.h-1).clamp_max(self.k.shape[0]-1)]
  for w0 in [1,4,12]:
   v.append((self.schg[i,k+1]-self.schg[i,(k-w0+1).clamp_min(0)])/w0)
  for off in [-2,-1,0,1,2]:
   kk=torch.minimum((k+off).clamp_min(0),end)
   v.extend([self.ic[i,kk,3],self.pc[i,kk],self.delt[i,j,kk]])
  v.append((self.schg[i,end+1]-self.schg[i,ko]).clamp_max(3));v.append(torch.log((self.price[s,end]+.05)/(p+.05)).clamp(-3,3))
  v.append(self.sim[i]);gp=self.ps;aa=self.pa
  a0=gp.avg(i,o,56);ac0=aa.avg(i,o,56)
  for ln,dt in [(7,o),(28,o),(91,o),(364,o),(35,t-364+17),(70,o-364),(56,t-728+28),(56,o-728)]:
   b=gp.avg(i,dt,ln);c=aa.avg(i,dt,ln);v.extend([((b+.08)/(a0+.08)).log(),c-ac0,((b/(c+.10)+.10)/(a0/(ac0+.1)+.10)).log()])
  return torch.cat([x,torch.stack(v,1)],1),sc,mu,on,cf
def train(off,out,steps=12500,seed=347,earliest=390,width=144):
 torch.manual_seed(seed);torch.set_num_threads(1);torch.set_float32_matmul_precision('high');d=read('/task',True);cut=d.y.shape[1]-off;f=PriceFeats(d,cut);bs=4096;sz=bs*18
 v=f.get(*f.sample(sz,cut,earliest));x=v[0];cfg=[x.shape[1],getcards(f),width,.18];net=LNet(*cfg).to(dev)
 net.mu.copy_(x[:,13:].mean(0));net.sd.copy_(x[:,13:].std(0).clamp_min(.05))
 ema=copy.deepcopy(net).requires_grad_(False);opt=torch.optim.AdamW(net.parameters(),lr=.00115,weight_decay=.035,fused=True)
 vals=[cut+j*28 for j in range(min(3,off//28))];ms=[Metric(d,o) for o in vals];best=2.;step=0
 print('price start',time.asctime(),flush=True)
 while step<steps:
  s,o,t=f.sample(sz,cut,earliest);vs=f.get(s,o,t);y=f.y[s,t];a=f.sm[s,t];w=(vs[1]+vs[2]*.25+.25)**(-.5)*(f.k[t]>=f.firstprice[s])
  day=(t-o)%7;wk=t[:,None]-day[:,None]+ten(np.arange(7));cfweek=f.cf[f.grp[s,None],wk];yweek=f.y[s[:,None],wk].sum(1);sa=(f.sm[s[:,None],wk]*cfweek).mean(1)/vs[-1]
  yavg=yweek/7*vs[-1]/cfweek.mean(1).clamp_min(.25);expa=(f.sm[s[:,None],wk]*cfweek).sum(1)/cfweek.sum(1)
  for st in range(0,len(s),bs):
   sl=slice(st,st+bs);u,q,m=net(*[v[sl] for v in vs]);ys=.60*y[sl]+.40*yavg[sl];aa=.60*a[sl]+.40*expa[sl];ww=w[sl];p0=u.exp()*q.sigmoid()
   loss=(ww*(aa*u.exp()-ys*u+.35*(p0-ys*(u+F.logsigmoid(q)))+.5*(m.exp()-ys*m))).mean()+.82*F.binary_cross_entropy_with_logits(q,aa)
   opt.param_groups[0]['lr']=.00115*min((step+1)/150,1)*(.09+.91*.5*(1+np.cos(np.pi*step/steps)))
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.7);opt.step();step+=1
   if step%5==0:torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),1-np.exp(-5/min(350,step/3)))
   if step%2200==0 or step==steps:
    print('price step',step,time.asctime(),flush=True);scores=[];ps=[]
    for oo,met in zip(vals,ms):
     p=parts(f,oo,ema);ps.append(p);pp=.7*p[:,:,0]*p[:,:,1]+.3*p[:,:,2];score=met.score(pp)
     bot=np.mean([np.sqrt(((mt@pp-y0)**2).mean(1))@ww0 for mt,ww0,y0 in met.m[-3:]])
     scores.append(.26*score+.74*bot)
    if not scores or np.mean(scores)<best:
     if scores:best=np.mean(scores)
     torch.save({'state':ema.state_dict(),'config':cfg},out+'.pt')
     for oo,p in zip(vals,ps):np.save('/tmp/'+os.path.basename(out)+'_'+str(oo)+'.npy',p)
   if step>=steps:break
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],*[int(i) for i in sys.argv[3:]])
