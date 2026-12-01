import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from common import *
from dataset import get_db,get_indices,Q
import torch
from torch import nn
import torch.nn.functional as F
import math, copy, argparse, time
torch.set_num_threads(1)
torch.set_float32_matmul_precision('high')
KEEP=(2,3,4,5,6,7,8,10,11,14,15,17,19,20,21,22,23,25,26,28,30,31,32,34,35,36,37)
BASE=(4,5,7,10,15,19,22,23,26,29,33,37)
MAXH=18

class Block(nn.Module):
 def __init__(self,d,drop):
  super().__init__(); self.l1=nn.LayerNorm(d); self.w=nn.Linear(d,d*2); self.o=nn.Linear(d*2,d); self.dr=nn.Dropout(drop)
 def forward(self,x):
  return x+self.dr(self.o(self.dr(F.gelu(self.w(self.l1(x))))))*.5
class NN(nn.Module):
 def __init__(self,nf,d=160,kind='gate',drop=.10,depth=3):
  super().__init__();self.kind=kind; self.d=d
  self.register_buffer('in_mu',torch.zeros(nf))
  self.register_buffer('in_sd',torch.ones(nf))
  self.register_buffer('bz',torch.arange(1,MAXH+1).float()[None,:])
  self.register_buffer('base_idx',torch.tensor(BASE))
  self.register_buffer('keep',torch.tensor(KEEP))
  self.inp=nn.Linear(nf,d)
  self.se=nn.Sequential(nn.Linear(5*Q,128),nn.GELU(),nn.Linear(128,d))
  if kind=='conv':
   self.cnn=nn.Sequential(nn.Conv1d(5,32,5,padding=2),nn.GELU(),nn.Conv1d(32,32,5,dilation=2,padding=4),nn.GELU(),nn.Conv1d(32,32,5,dilation=4,padding=8),nn.GELU())
   self.cpr=nn.Linear(32*8,d)
  self.sep=nn.Linear(len(KEEP)*3,d)
  self.blocks=nn.Sequential(*[Block(d,drop) for i in range(depth)],nn.LayerNorm(d))
  self.w=nn.Linear(d,len(KEEP)*2)
  self.de=nn.Linear(d,9+MAXH)
  self.phase=nn.Sequential(nn.Linear(d//2+13,56),nn.GELU(),nn.Linear(56,32),nn.GELU(),nn.Linear(32,1))
  self.p_proj=nn.Linear(d,d//2)
  nn.init.normal_(self.w.weight,std=.016);nn.init.zeros_(self.w.bias)
  nn.init.normal_(self.de.weight,std=.008);nn.init.zeros_(self.de.bias)
  nn.init.normal_(self.phase[-1].weight,std=.007);nn.init.zeros_(self.phase[-1].bias)
 def forward(self,X,S,B,A,H):
  ff=torch.asinh(((X-self.in_mu)/self.in_sd).clamp(-60,60))
  # A local volatility scale allows the same network to serve quiet and noisy series.
  amp=(.055+.80*A[:,2:3]).clamp(.045,1.4)
  seq=torch.cat([S[:,:4]/amp[:,:,None],S[:,4:]],dim=1).clamp(-14,14)
  seq=seq*seq[:,4:5]
  bbase=B.index_select(2,self.base_idx).mean(2)
  bb=B.index_select(2,self.keep)
  hn=(self.bz/H[:,None]).clamp(0,1)
  bp=((bb-bbase[:,:,None])/amp[:,:,None]).clamp(-9,9)
  mid=((H.long()-1)//2); ix=torch.arange(X.shape[0],device=X.device)
  ffh=.60*self.inp(ff)+.7*self.se(seq.flatten(1))+.36*self.sep(torch.cat([bp[:,0],bp[ix,mid],bp[ix,H.long()-1]],dim=1))
  if self.kind=='conv':
   cp=F.adaptive_avg_pool1d(self.cnn(seq),8).flatten(1); ffh=ffh+.35*self.cpr(cp)
  z=self.blocks(ffh)
  weight=self.w(z).reshape(-1,2,len(KEEP))
  mix=F.softmax(weight[:,:1]+(hn[:,:,None]-.5)*weight[:,1:],dim=-1)
  pred=(bb*mix).sum(2)*.87+.13*bbase
  co=self.de(z)
  xn=hn*4
  knots=torch.stack([torch.clamp(1-(xn-i).abs(),0,1) for i in range(5)],-1)
  curb=(knots*co[:,None,:5]).sum(-1)
  # Shared decoder for seasonal effects in comparable positions across horizons.
  m=X[:,3].long().clamp(1,32)
  s=(self.bz.long()-1)%m[:,None]
  rev=s-(m[:,None])
  lagvals=[]
  for j in range(4):
   las=(rev-j*m[:,None]).clamp(-Q,-1)
   vals=torch.gather(seq[:,0],1,Q+las)
   lagvals.append(vals)
   lagvals.append(torch.gather(seq[:,4],1,Q+las))
  sfe=torch.stack(lagvals+[hn,torch.sin(2*torch.pi*s/m[:,None]),torch.cos(2*torch.pi*s/m[:,None]),(bp[:,:,1]).clamp(-5,5), bbase/amp],-1).clamp(-14,14)
  pp=self.phase(torch.cat([.50*self.p_proj(z)[:,None,:].expand(-1,MAXH,-1),sfe],-1)).squeeze(-1)
  dt=(curb+.10*co[:,9:]+.70*pp).clamp(-2.8,2.8)*amp
  if self.kind=='direct':
   pred=.65*bbase+.35*pred
   dt=dt*1.40
  return pred+dt

class SparseBasis(nn.Module):
 def __init__(self,nf,d=96,kind='basis',drop=.20,depth=2):
  super().__init__(); self.kind=kind
  self.register_buffer('in_mu',torch.zeros(nf))
  self.register_buffer('in_sd',torch.ones(nf))
  self.register_buffer('hh',torch.arange(1,MAXH+1).float()[None,:])
  self.register_buffer('base_ticks',torch.tensor(KEEP))
  inds=list(range(2,11))+[j for j in range(11,211) if (j-11)%10 in [0,2,3,4,8]]+list(range(252,358))
  self.register_buffer('feature_indices',torch.tensor(inds))
  self.inp=nn.Linear(len(inds),d)
  self.meta=nn.Linear(10,d)
  self.seq=nn.Conv1d(5,24,kernel_size=7,padding=3)
  self.sproj=nn.Linear(24*8,d)
  self.blocks=nn.Sequential(*[Block(d,drop) for _ in range(depth)],nn.LayerNorm(d))
  self.dr=nn.Dropout(drop)
  self.w=nn.Linear(d,2*len(KEEP))
  self.tr=nn.Linear(d,7)
  self.seas=nn.Sequential(nn.Linear(14+d//3,42),nn.SiLU(),nn.Dropout(drop*.5),nn.Linear(42,1))
  self.pp=nn.Linear(d,d//3)
  self.u=nn.Linear(d,MAXH)
  for name in [self.tr,self.seas[-1],self.w,self.u]:
   nn.init.normal_(name.weight,std=.015)
   nn.init.zeros_(name.bias)
 def forward(self,X,S,B,A,H):
  f=F.one_hot(X[:,0].long().clamp(0,3),4)
  c=F.one_hot(X[:,1].long().clamp(0,5),6)
  e=self.meta(torch.cat([f,c],dim=1).float())
  amp=(.060+.6*A[:,2:3]).clamp(.04,1.65)
  seq=(S[:,:4]/amp[:,:,None]).clamp(-13,13)*S[:,4:5]
  if self.training:
   seq=F.dropout1d(seq,p=.16,training=True)
   seq=seq+(.045*torch.randn_like(seq))*S[:,4:5]
  seq=torch.cat([seq,S[:,4:]],dim=1)
  f0=torch.asinh(((X-self.in_mu)/self.in_sd).clamp(-65,65)).index_select(1,self.feature_indices)
  f0=self.dr(f0)
  z=.43*e+.60*self.inp(f0)+.64*self.sproj(F.adaptive_avg_pool1d(F.silu(self.seq(seq)),8).flatten(1))
  z=self.blocks(z)
  h1=(self.hh/H[:,None]).clamp(0,1); half=h1-.5
  mix=self.w(z).reshape(len(z),2,len(KEEP))
  w=F.softmax(mix[:,0:1]+mix[:,1:2]*half[:,:,None],dim=2)
  bb=B.index_select(2,self.base_ticks)
  mid=(bb*w).sum(-1)
  cur=self.tr(z)
  ar=h1*5
  spline=sum([torch.clamp(1-(ar-i).abs(),0,1)*cur[:,i:i+1] for i in range(6)])
  delta_s=seq[:,0:1]-seq[:,1:2]
  m=X[:,3].long().clamp(1,32); q=(self.hh.long()-1)%m[:,None]
  ind=(q-m[:,None])
  lags=[]
  # phase-aligned short and full-cycle baselines and residuals.
  for j in range(3):
   xx=ind-j*m[:,None]
   x1=torch.gather(seq[:,0],1,(Q+xx).clamp(0,Q-1))
   x2=torch.gather(seq[:,1],1,(Q+xx).clamp(0,Q-1))
   x3=torch.gather(seq[:,4],1,(Q+xx).clamp(0,Q-1))
   lags.extend([x1*x3,x2*x3,x3])
  spike=torch.stack(lags+[h1,mid/amp,(B[:,:,3]-mid)/amp,torch.sin(2*torch.pi*q/m[:,None]),torch.cos(2*torch.pi*q/m[:,None])],-1).clamp(-16,16)
  alpha=self.seas(torch.cat([self.pp(z)[:,None,:].expand(-1,MAXH,-1),spike],-1)).squeeze(-1)
  delta=(cur[:,6:7]*.25+spline*.71+alpha*.76*(m[:,None]>1)+.075*self.u(z)).clamp(-2.25,2.25)*amp
  return mid+delta

def build_net(nf,d,kind,drop,depth):
 return (SparseBasis if kind=='basis' else NN)(nf,d,kind,drop,depth)

def pad(v,n,val=0):
 s=v.shape
 z=np.full((s[0],n)+s[2:],val,dtype=v.dtype);z[:,:s[1]]=v
 if s[1]<n and val==0:z[:,s[1]:]=v[:,s[1]-1:s[1]]
 return z
def collect(rs,fold,which,selection=None):
 vals=[[] for _ in range(9)]
 for fi in range(4):
  d=get_db(fi);idx=d['idx']; h=d['Y'].shape[1]
  it,iv,msk,T=get_indices(d,rs,fold)
  if which=='train':
   isel=it
   n=d['ep']; rec=T-n
   w=(np.clip(T-4,1,None)**(-.58))*(.47+.53*np.exp(-.045*rec))
   if selection=='late':
    w=w*(.35+.65*np.exp(-.115*rec))
   mask=msk[isel]
  else:
   isel=iv;w=np.ones(len(it));mask=np.isfinite(d['Y'][isel])
  if not isel.any(): continue
  xd=d['X'][isel]; sd=d['S'][isel];bd=d['B'][isel]; ad=d['A'][isel]; yd=d['Y'][isel]
  nuse=np.flatnonzero(isel)
  dmask=mask&np.isfinite(yd)
  tv=[xd,sd,pad(bd,MAXH),ad,np.full(len(xd),h,dtype='f'),pad(yd,MAXH,np.nan),pad(dmask,MAXH,False),w[nuse],idx[nuse]]
  if h<MAXH:tv[6][:,h:]=False
  for l,v in zip(vals,tv):l.append(v)
 return [np.concatenate(v) for v in vals]
def tens(a,dev):
 return [torch.tensor(np.nan_to_num(v,nan=0.,posinf=8.,neginf=-8.),dtype=torch.bool if v.dtype==bool else torch.float32,device=dev) for v in a]
def predict_model(net,X,S,B,A,H,dev):
 nv=tens([X,S,pad(B,MAXH),A,H],dev)
 net.eval()
 with torch.inference_mode():
  pp=torch.cat([net(*(x[i:i+1024] for x in nv)) for i in range(0,len(X),1024)],0).cpu().numpy()
 return pp[:,:B.shape[1]]
def unpack(rs,p,idx,A,H):
 ar=np.full((len(rs),max(r['horizon'] for r in rs)),np.nan)
 for i,(j,h) in enumerate(zip(idx,H.astype(int))):
  z=p[i,:h]
  ar[j,:h]=A[i,0]*(np.exp(np.clip(z,-8,7)) if A[i,1]>0 else np.sinh(np.clip(z,-8,7)))
 return ar
def predict_val(net,va,vt,rs):
 net.eval()
 with torch.inference_mode():
  p=torch.cat([net(*(x[i:i+1024] for x in vt[:5])) for i in range(0,len(va[0]),1024)]).cpu().numpy()
 return unpack(rs,p,va[-1],va[3],va[4])
def criterion(p,tar,mask,amp,wt,smooth=.008):
 diff=(p-tar); mod=torch.sqrt(diff.square()+smooth**2)-smooth
 sc=2*torch.tanh(mod*.5)
 adj=(.16+amp).pow(-wt)
 return ((sc*mask).sum(1)/mask.sum(1).clamp(min=1) * adj).mean()
def fit(rs,fold,args):
 dev='cuda' if torch.cuda.is_available() else 'cpu'
 torch.manual_seed(args.seed+53*fold); np.random.seed(args.seed+53*fold)
 tr=collect(rs,fold,'train',args.selection); va=collect(rs,fold,'val')
 tt=tens(tr[:-1],dev); vt=tens(va[:-1],dev)
 net=build_net(tr[0].shape[-1],args.width,args.kind,args.drop,args.depth).to(dev)
 mu=np.nanmedian(tr[0],axis=0).astype('f')
 icov=np.nanquantile(np.abs(tr[0]-mu),.7,axis=0).astype('f')
 ss=np.maximum(.012,icov+.04*np.nanstd(tr[0],axis=0))
 net.in_mu.copy_(torch.tensor(mu,device=dev));net.in_sd.copy_(torch.tensor(ss,device=dev))
 ema=copy.deepcopy(net)
 truth1=truth(rs,fold)
 opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.035,fused=(dev=='cuda'))
 bs=args.batch
 ns=max(50,len(tr[0])//bs)
 ns=min(ns,args.steps)
 print('start',fold,dev,len(tr[0]),len(va[0]),ns,args,flush=True)
 w=tt[7].clamp(min=1e-12)
 groupfactor=torch.ones_like(tt[4])
 if args.balance:
  lv,lc=tt[4].unique(return_counts=True)
  for a,b in zip(lv,lc): groupfactor[tt[4]==a]=(lc.max()/b).pow(args.balance)
 w=w*groupfactor
 store={}
 for ep in range(1,(min(args.stop,args.epochs) if args.stop else args.epochs)+1):
  rt=time.time(); net.train()
  lr=args.lr*(min(1,ep/2))*(.18+.82*(.5+.5*math.cos(math.pi*(ep-1)/args.epochs)))
  opt.param_groups[0]['lr']=lr
  indices=torch.multinomial(w,ns*bs,replacement=True).reshape(ns,bs)
  losslog=[]
  for st,sel in enumerate(indices):
   fx,s,b,a,h,y,mask,w0=(v[sel] for v in tt)
   pred=net(fx,s,b,a,h)
   loss=criterion(pred,y,mask,a[:,2],args.nweight,args.smooth)
   opt.zero_grad(set_to_none=True); loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1)
   opt.step()
   with torch.no_grad():
    if ep==1 and st==0:ema.load_state_dict(net.state_dict())
    else:
     coeff=1./min(200,1+(ep-1)*ns+st)
     torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),coeff)
   losslog.append(loss.detach())
  if ep==1 or ep%args.every==0 or ep==args.epochs:
   p=predict_val(ema,va,vt,rs)
   if fold:
    print('eval',fold,ep,report(p,truth1,rs),f'loss={torch.stack(losslog).mean().item():.4f}, dt={time.time()-rt:.1f}',flush=True)
   else: print('eval',fold,ep, np.nanmean(p),f'loss={torch.stack(losslog).mean().item():.4f}, dt={time.time()-rt:.1f}',flush=True)
   np.save(OUT/f'{args.name}e{ep}_{fold}.npy',p)
   store[ep]={k:v.detach().cpu().clone() for k,v in ema.state_dict().items()}
 if fold==0 or args.savefold:
  torch.save(dict(states=store,config=dict(nf=tr[0].shape[-1],d=args.width,kind=args.kind,drop=args.drop,depth=args.depth)),OUT/f'{args.name}_{fold}.pt')
def load_nn(path,device='cpu',epochs=None):
 d=torch.load(path,map_location='cpu')
 if not epochs: epochs=[max(d['states'])]
 p=[]
 for ep in epochs:
  net=build_net(**d['config']).to(device)
  net.load_state_dict(d['states'][ep])
  p.append(net.eval())
 return p
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--folds',default='1,2,5')
 p.add_argument('--name',default='nnA')
 p.add_argument('--kind',default='gate')
 p.add_argument('--seed',type=int,default=2361)
 p.add_argument('--epochs',type=int,default=30)
 p.add_argument('--stop',type=int,default=0)
 p.add_argument('--every',type=int,default=3)
 p.add_argument('--width',type=int,default=160)
 p.add_argument('--depth',type=int,default=3)
 p.add_argument('--batch',type=int,default=640)
 p.add_argument('--steps',type=int,default=240)
 p.add_argument('--nweight',type=float,default=.3)
 p.add_argument('--lr',type=float,default=.00075)
 p.add_argument('--balance',type=float,default=.33)
 p.add_argument('--drop',type=float,default=.10)
 p.add_argument('--smooth',type=float,default=.009)
 p.add_argument('--selection',default='normal')
 p.add_argument('--savefold',action='store_true')
 args=p.parse_args()
 rs=read()
 for fold in map(int,args.folds.split(',')): fit(rs,fold,args)
