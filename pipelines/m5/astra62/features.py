from data import *
import torch,torch.nn.functional as F
dev='cuda' if torch.cuda.is_available() else 'cpu'
def ten(x,dtype=None):return torch.as_tensor(x,device=dev,dtype=dtype)
def cs(y):return F.pad(torch.cumsum(y,dim=1),(1,0))
class Series:
 def __init__(self,y,dow=False):
  self.c=cs(y)
  if dow:self.dow=F.pad(torch.cumsum(F.pad(y,(0,(-y.shape[1])%7)).reshape(len(y),-1,7),dim=1).reshape(len(y),-1),(7,0))
 def avg(self,s,o,l,offset=0):
  b=(o-offset).clamp(0,self.c.shape[1]-1);a=(b-l).clamp_min(0)
  return (self.c[s,b]-self.c[s,a])/(b-a).clamp_min(1)
 def wd(self,s,o,t,weeks):
  b=o-1-(o-1-t)%7+7;a=b-7*weeks
  return (self.dow[s,b]-self.dow[s,a.clamp_min(0)])/weeks
class Features:
 def __init__(self,d):
  self.d=d;self.n,self.T=d.y.shape; self.h=d.h;self.y=ten(d.y); self.bot=Series(self.y,True)
  # integer time index of last sale, cumulative nunique and second moment
  self.nz=cs((self.y>0).float())
  self.last=torch.cummax((self.y>0).int()*torch.arange(1,self.T+1,device=dev,dtype=torch.int32),dim=1)[0].to(torch.int16)
  self.sq=cs(self.y**2)
  self.ids=ten(d.codes)
  self.groups=[]
  for cols in [[0],[4,0],[3,1]]:
   g=grouping(d,cols);mat=gmat(g);a=(mat@d.y)/np.asarray(mat.sum(1)); self.groups.append((ten(g,torch.long),Series(ten(np.asarray(a)),True)))
  self.k=ten(d.k);self.price=ten(d.price);self.prc=cs(self.price)
  self.firstprice=ten(np.argmax(d.price>0,axis=1))
  self.medprice=ten(np.nan_to_num(np.nanmedian(np.where(d.price==0,np.nan,d.price),axis=1),nan=1.)) # used for reference only; prices known exog
  self.snap=ten(d.snap);c=d.cal
  evnames=sorted(set(c.event_name_1.dropna())|set(c.event_name_2.dropna())); ev={e:i+1 for i,e in enumerate(evnames)}
  self.ev=[ten(c[k].map(ev).fillna(0).astype(int).values) for k in ['event_name_1','event_name_2']]
  self.cal=ten(np.stack([c.date.dt.day,c.month,c.date.dt.dayofyear,c.date.dt.weekday,(c.date+pd.offsets.MonthEnd(0)).dt.day-c.date.dt.day]))
  self.names=None
 def get(self,s,o,t):
  b=self.bot;x=[];names=[]
  def put(name,v): names.append(name);x.append(v.float())
  def log(name,v): put(name,v.clamp_min(0).log1p())
  # categorical inputs at beginning
  for j,nm in enumerate(IDS):put(nm,self.ids[j,s])
  dow=self.cal[3,t];day=self.cal[0,t];month=self.cal[1,t];snap=self.snap[self.ids[4,s],t]
  for nm,v in [('weekday',dow),('snap',snap),('month',month),('day',day),('ev',self.ev[0][t]),('ev2',self.ev[1][t]),('evbefore',self.ev[0][(t+1).clamp_max(self.k.shape[0]-1)]),('evafter',self.ev[0][t-1])]:put(nm,v)
  put('h',(t-o)/28); put('siny',torch.sin(self.cal[2,t]*(2*np.pi/365.25)));put('cosy',torch.cos(self.cal[2,t]*(2*np.pi/365.25)))
  av={i:b.avg(s,o,i) for i in [7,14,28,56,91,182,364]};scale=.4*av[28]+.35*av[56]+.25*av[91]+.15
  for l,v in av.items(): log('avg%d'%l,v)
  for l,off in [(7,7),(14,14),(28,28),(28,56),(91,91)]:
   log('av%d_%d'%(l,off),b.avg(s,o,l,off))
  for j in [1,2,3,4,5,6,7]:log('lag%d'%j,self.y[s,o-j])
  for l in [7,28,91,364]:
   rate=(self.nz[s,o]-self.nz[s,(o-l).clamp_min(0)])/l;put('nonzero%d'%l,rate)
  for l in [28,91]:
   std=((self.sq[s,o]-self.sq[s,(o-l).clamp_min(0)])/l-av[l]**2).clamp_min(0).sqrt();log('std%d'%l,std)
  log('dormant',o-self.last[s,o-1].long())
  for w in [4,12,26,52]:
   wd=b.wd(s,o,t,w);log('wd%d'%w,wd);put('wdr%d'%w,((wd+.4)/(av[min(av,key=lambda z:abs(z-7*w))]+.4)).log())
  for l in [28,84]:
   log('yago%d'%l,b.avg(s,t-364+l//2,l))
  for j,(grp,ser) in enumerate(self.groups):
   i=grp[s];a28=ser.avg(i,o,28);a91=ser.avg(i,o,91);a364=ser.avg(i,o,364)
   def rel(n,v,u):put('g%d_'%j+n,((v+.10)/(u+.10)).log())
   log('grp%d'%j,a28);rel('recent',a28,a91);rel('yr',a91,a364)
   for w in [8,26]: rel('wd%d'%w,ser.wd(i,o,t,w),ser.avg(i,o,w*7))
   for ln in [28,56]:
    season=ser.avg(i,t-364+ln//2,ln);lastyr=ser.avg(i,o-364,56);rel('season%d'%ln,season,lastyr)
    if j==0:rel('yrlvl%d'%ln,season,a91)
   if j==0:
    rel('season2',ser.avg(i,t-728+28,56),ser.avg(i,o-728,56))
    rel('latest',ser.avg(i,o,7),a28)
  w=self.k[t];pr=self.price[s,w];med=self.medprice[s];log('price',pr); put('prel', (pr/(med+.001)).clamp(0,5))
  for l in [1,4,13]:
   ref=(self.prc[s,w]-self.prc[s,(w-l).clamp_min(0)])/l;put('pchg%d'%l,((pr+.1)/(ref+.1)).log().clamp(-3,3))
  log('age',(w-self.firstprice[s]).clamp_min(0));put('released',(w>=self.firstprice[s]).float())
  self.names=names
  return torch.stack(x,dim=1),scale
 def sample(self,B,cut,earliest,mode=0):
  s=torch.randint(self.n,(B,),device=dev);upper=(cut-self.h-(self.T%7))//7+1;lower=max((earliest-self.T%7+6)//7,10); o=torch.randint(lower,upper,(B,),device=dev)*7+self.T%7
  t=o+torch.randint(self.h,(B,),device=dev)
  return s,o,t
 def plan(self,o,bs=32768):
  n=self.n;h=self.h
  for start in range(0,n*h,bs):
   v=torch.arange(start,min(n*h,start+bs),device=dev);s=v//h;t=o+v%h
   yield s,torch.full_like(s,o),t
