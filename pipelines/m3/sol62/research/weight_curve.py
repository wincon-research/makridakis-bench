import numpy as np,json
from scipy.optimize import minimize
from common import FREQS,CATS
def gating(stat,h,mode,par):
 n=len(stat);t=(np.arange(1,h+1)-.5)/h
 if mode in ('lead','joint','short'):
  u=np.broadcast_to(t[None,:],(n,h))
  if mode=='short':
   u=np.clip(2*u-.35,0,1)
 if mode in ('joint','noise','style','season'):
  a=np.clip(.5+(stat[:,0]-par[0])/(par[1]*3.2),.02,.98)
  if mode=='style':
   sa=np.clip(.50+(stat[:,1]-par[2])/(par[3]*2.6),.02,.98)
   a=.52*a+.48*sa
  if mode=='season':
   a=np.clip(.52+(stat[:,2]-par[4])/(par[5]*3.2),.02,.98)
  a=np.broadcast_to(a[:,None],(n,h))
 if mode=='joint':
  return np.stack([(1-u)*(1-a),(1-u)*a,u*(1-a),u*a],-1)
 if mode in ('noise','style','season'):u=a
 return np.stack([1-u,u],-1)
def style(d):
 return np.stack([np.log(.023+d['A'][:,2]),np.log(.03+np.abs(d['B'][:,-1,23]-d['B'][:,0,23])),d['X'][:,6]],-1)
def solve(x,y,w,prior,lam):
 ng,nc=prior.shape
 w=w/w.sum()
 x=np.ascontiguousarray(x,dtype=float); y=np.ascontiguousarray(y,dtype=float)
 def loss0(c):
  r=x@c # y is already subtracted in every active block
  v=np.sqrt(r*r+.008**2)
  rt=np.tanh(.5*v)
  f=2*rt@w
  g=(w*(1-rt*rt)*r/v)@x
  pr=prior.ravel()
  f+=lam*np.sum((c-pr)**2)
  g+=2*lam*(c-pr)
  return f,g
 X=np.zeros((ng,ng*nc))
 for i in range(ng):X[i,i*nc:(i+1)*nc]=1.
 co0=prior.ravel()
 res=minimize(loss0,co0,method='SLSQP',jac=True,bounds=[(0,1)]*len(co0),
  constraints=[dict(type='eq',fun=lambda z:X@z-1,jac=lambda z:X)],options={'ftol':1e-11,'maxiter':95})
 w=np.maximum(0,res.x.reshape(ng,nc))
 return w/w.sum(-1,keepdims=True)
def fit_mode(parts,ds,baseweights,rs,lam,mode):
 blocks=[]
 styles={f:[] for f in range(4)}
 for p,y,ww,f in parts:
  for fi,d in ds[f].items():
   ss=style(d); styles[fi].append(ss)
   i=d['idx'];h=d['B'].shape[1]; valid=np.isfinite(y[i,:h])&np.all(np.isfinite(p[i,:h]),-1)
   blocks.append((fi,ss,valid,p[i,:h],y[i,:h],ww[i],d['X'][:,1].astype(int)))
 pars={}
 for fi,a in styles.items():
  xx=np.concatenate(a)
  mu=np.median(xx,axis=0); st=np.maximum(np.array([.25,.27,.1]),np.quantile(abs(xx-mu),.68,axis=0))
  pars[fi]=np.stack([mu,st],axis=-1).ravel()
 uall=[]
 for fi,ss,valid,p,y,ww,c in blocks:
  g=gating(ss,p.shape[1],mode,pars[fi])
  ix,k=np.nonzero(valid)
  ids=np.isfinite(y[ix,k])
  py=np.log(np.maximum(p[ix,k,:],1e-9))-np.log(np.maximum(y[ix,k,None],1e-9))
  Z=(g[ix,k,:,None]*py[:,None,:]).reshape(len(ix),-1)
  uall.append([Z,y[ix,k],ww[ix],fi+np.zeros(len(ix),dtype=int),c[ix]])
 X,Y,W,FI,C=[np.concatenate(v) for v in zip(*uall)]
 nb=len(baseweights[0,-1]); ng=X.shape[1]//nb
 ps={}
 for fi in range(4):
  ids=np.flatnonzero(FI==fi)
  co0=np.tile(baseweights[fi,-1],(ng,1))
  cf=solve(X[ids],Y[ids],W[ids],co0,lam)
  ps[fi,-1]=cf
  for ci in range(6):
   j=ids[C[ids]==ci];co=np.tile(baseweights[fi,ci],(ng,1))
   lo=lam*(1.45+2200/max(300,len(j)))
   cl0=np.mean(cf-co0,axis=0)
   pri=co+.40*(cf-co0-cl0[None,:])
   pri=np.maximum(1e-5,pri);pri=pri/pri.sum(-1,keepdims=True)
   ps[fi,ci]=solve(X[j],Y[j],W[j],pri,lo) if len(j)>350 else pri
 return dict(weights={f'{fi},{ci}':c.tolist() for (fi,ci),c in ps.items()},params={str(k):v.tolist() for k,v in pars.items()},mode=mode)
def apply_curve(d,h,fi,cfg):
 cc=d['X'][:,1].astype(int)
 W=np.array([cfg['weights'].get(f'{fi},{c}',cfg['weights'][f'{fi},-1']) for c in cc])
 G=gating(style(d),h,cfg['mode'],cfg['params'][str(fi)])
 wt=np.einsum('ihg,igm->ihm',G,W)
 return wt
if __name__=='__main__':
 from common import *
 import stack as st
 import blendlocal as bl
 from dataset import get_db,get_indices
 import argparse,json
 p=argparse.ArgumentParser()
 p.add_argument('--names',default='local,nnb,linA,gba,gbb,gbg,gbhs,rec1')
 p.add_argument('--mode',default='lead,short,noise,joint,season')
 p.add_argument('--lam',default='.012,.036,.075')
 p.add_argument('--folds',default='1,2,3,5,6')
 args=p.parse_args()
 rs=read();fs=list(map(int,args.folds.split(',')));ng=args.names.split(',')
 ds={}
 for k in fs:
  ds[k]={}
  for fi in range(4):
   d=get_db(fi);_,iv,_,_=get_indices(d,rs,k);ds[k][fi]={n:v[iv] for n,v in d.items()}
 scores={}
 for f in (1,5,0):
  fset=[2,3,6] if f else fs
  ns=[n for n in bl.names if (OUT/f'{n}_1.npy').exists()]
  part=bl.make_parts(rs,fset,ns,f or None)
  wl=bl.fit(part,rs,ns)
  def pget(k,loc):
   rr=[]
   for n in ng:
    try:rr.append(st.read_model(k,n,rs,loc))
    except FileNotFoundError:rr.append(loc)
   return np.stack(rr,-1)
  pp=[(pget(k,bl.infer(z,wl,rs)),y,w,k) for z,y,w,k in part]
  w=st.solve(pp,rs,ng,.045,.065)
  for mode in args.mode.split(','):
   for lam in map(float,args.lam.split(',')):
    u=fit_mode(pp,ds,w,rs,lam,mode)
    for k in [f] if f else fs:
     y=truth(rs,k)
     z=pget(k,bl.infer(bl.loadp(k,ns),wl,rs));p=bl.infer(z,w,rs)
     po=p.copy()
     for fi,d in ds[k].items():
      h=d['B'].shape[1]
      ii=d['idx'];ww=apply_curve(d,h,fi,u)
      po[ii,:h]=np.exp(np.sum(ww*np.log(np.maximum(z[ii,:h],1e-9)),axis=-1))
     print('curve',f,k,mode,lam,report(po,y,rs),'stat',report(p,y,rs),flush=True)
     np.save(OUT/f'curve{mode}{lam:.3f}_c{f}_{k}.npy',po)
    if not f:
     u['names']=ng
     json.dump(u,open(f'/tmp/curve{mode}{lam:.3f}.json','w'))
