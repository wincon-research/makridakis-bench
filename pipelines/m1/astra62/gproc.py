import numpy as np,torch,math
from common import *
from features import slope
def gp_batch(rs,mode,rob,trainsteps,dev,saved=None,save=None):
 # input supplied as observed series already truncated
 lens=np.array([len(r['y']) for r in rs]);n=min(max(lens),140);m=rs[0]['season_length'];h=rs[0]['horizon']
 X=np.zeros((len(rs),n));K=np.zeros_like(X);locs=[];sds=[]
 for i,r in enumerate(rs):
  y=np.maximum(1.e-10,r['y'][-n:]);l=len(y);loc=np.median(y[-min(l,max(4,m)):]);x=np.log(y/loc) if mode==0 else y/loc-1.
  dx=np.diff(x);lv=(np.mean(abs(dx))*.57+np.median(abs(dx))*.27+np.std(x[-min(l,10):])*.14+.002) if l>1 else .1
  X[i,-l:]=x/lv;K[i,-l:]=1;locs.append(loc);sds.append(lv)
 def ten(x):return torch.as_tensor(x,dtype=torch.float32,device=dev)
 x=ten(X);mask=ten(K);B=len(x)
 tt=ten(np.arange(n+h)-(n-1));tt1=ten(np.arange(n+h)+1);dst=(tt[:,None]-tt[None,:]).abs();tlag=dst[None,:,:];eye=torch.eye(n,device=dev)[None,:,:]
 walk=torch.minimum(tt1[:,None],tt1[None,:])[None,:,:]
 phase=((dst%m)==0).float()[None,:,:];fh=(tt>0).float()
 def par(v,lo,hi):return torch.exp(v.clamp(lo,hi))[:,None,None]
 init=np.tile(np.array([-.45,-1.,.0,1.0,-2.85,0.,-.8,1.55,3.0,-3.3,1.8,3.15]),(B,1))
 # tune noise, random walk, stationary short and long terms, smooth linear slope, seasonal pattern
 params=ten(init).requires_grad_();init=ten(init)
 opt=torch.optim.Adam([params],lr=.10)
 obsvar=torch.ones_like(x);valid=mask[:,:,None]*mask[:,None,:]
 def kernel():
  sig=par(params[:,0],-4,3);rw=par(params[:,1],-6,2);am1=par(params[:,2],-5,4);am2=par(params[:,3],-5,4);sl=par(params[:,4],-7,1.8)
  seas=par(params[:,5],-6,4);seas2=par(params[:,6],-6,4)
  l1=par(params[:,7],-.5,3.6);l2=par(params[:,8],1.5,5.3)
  # stationary Matérn 3/2 and 5/2; local slope and level uncertainty; damp linear extrapolation
  z1=tlag/l1;z2=tlag/l2
  t=tt1.clone();t[n:]=n+torch.cumsum(.97**torch.arange(1,h+1,device=dev),dim=0)
  cov=45.+(rw**2)*walk+(am1**2)*(1+z1)*torch.exp(-z1)+(am2**2)*(1+z2+z2*z2/3)*torch.exp(-z2)+(sl**2)*(t[None,:,None]/3)*(t[None,None,:]/3)
  if m>1:
   # seasonal drift and smoother seasonal harmonics
   ls=par(params[:,11],2,6)
   cov=cov+phase*(seas**2+seas2**2*torch.exp(-tlag/ls))
  train=cov[:,:n,:n]*valid+eye*((sig**2)*obsvar[:,None,:]+.009+1-mask[:,None,:])
  return train,cov,sig
 if saved is not None and all((r['series_id'] in saved and len(saved[r['series_id']])==len(r['y'])+12) for r in rs):
  obsvar=torch.ones_like(x)
  for i,r in enumerate(rs):
   arr=saved[r['series_id']];params.data[i]=ten(arr[:12]);lv=min(n,len(arr)-12);obsvar[i,-lv:]=ten(arr[-lv:])
  trainsteps=0
 for step in range(trainsteps+1):
  train,cov,sig=kernel()
  chol,info=torch.linalg.cholesky_ex(train)
  # safe fallback on poor numerical conditioning
  if info.any():
   train=train+eye*(info!=0)[:,None,None]*.2;chol=torch.linalg.cholesky(train)
  al=torch.cholesky_solve(x[:,:,None],chol).squeeze(2)
  if step==trainsteps:break
  if rob and step in (10,23,40):
   with torch.no_grad():
    jii=torch.cholesky_inverse(chol).diagonal(dim1=1,dim2=2).clamp(min=1e-6)
    stdres=(al/jii.sqrt()).abs()
    obsvar=((stdres**2+4)/5).clamp(.8,12)*mask+1-mask
  ld=chol.diagonal(dim1=1,dim2=2).log()
  nll=(ld*mask+.5*x*al).sum(1)
  prior=((params-init)**2 *ten([.36,.35,.32,.42,.38,.23,.48,.64,.75,2.,2.,.7])).sum(1)
  loss=(nll+prior).sum();opt.zero_grad(set_to_none=True);loss.backward();opt.step()
 with torch.no_grad():
  if save is not None:
   for i,r in enumerate(rs):
    lv=min(n,len(r['y']));save[r['series_id']]=np.r_[params[i].detach().cpu().numpy(),obsvar[i,-lv:].detach().cpu().numpy()]
  cross=cov[:,n:,:n]*mask[:,None,:]
  mu=(cross@al[:,:,None]).squeeze(2)
  vv=(cov[:,n:,n:].diagonal(dim1=1,dim2=2)+sig.squeeze(-1)**2-(cross.transpose(1,2)*torch.cholesky_solve(cross.transpose(1,2),chol)).sum(1)).clamp(min=.01,max=10000)
  sd=ten(sds)[:,None];mu=mu*sd;vv=vv*sd**2
  if mode==0:
   v0=mu;var=vv.clamp(max=2.)
  else:
   v0=torch.log((1+mu).clamp(.04,25));var=(vv/(1.+mu).clamp(min=.2)**2).clamp(max=2.)
  center=ten(np.log(locs))[:,None]
  return torch.stack((center+v0.clamp(-3.,3.),var),-1).detach().cpu().numpy()
def gps(rs,fold,mode,rob=1,it=40,saved=None,save=None):
 dev='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(2)
 hs=[r['horizon'] for r in rs];out=np.zeros((len(rs),max(hs),2));groups={}
 for i,r in enumerate(rs):groups.setdefault((r['season_length'],r['horizon'],min(10,split(r,fold)//14)),[]).append(i)
 for k,ids in groups.items():
  for j in range(0,len(ids),100):
   si=ids[j:j+100];rows=[dict(rs[i],y=rs[i]['y'][:split(rs[i],fold)]) for i in si]
   v=gp_batch(rows,mode,rob,it,dev,saved,save)
   out[si,:k[1]]=v
 return out
if __name__=='__main__':
 import sys,time
 rs=records()
 for fold in map(int,sys.argv[1:]):
  for mode in (0,1):
   st=time.time();v=gps(rs,fold,mode);np.save('/tmp/exp/gp'+str(mode)+'_'+str(fold)+'.npy',v);Y=test_arrays(rs,fold);print(fold,mode,time.time()-st,flush=True)
   for q in (0,.55,1):score(np.exp(v[:,:,0]-v[:,:,1]*q),Y,rs,True)
