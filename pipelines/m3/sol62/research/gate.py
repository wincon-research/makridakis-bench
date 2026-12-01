import numpy as np
from scipy.optimize import minimize
from common import FREQS,CATS
def stat_style(d,h):
 x,s,b,a=(d[v] for v in ('X','S','B','A'))
 n=len(x)
 no=np.maximum(.002,a[:,2]); amp=(.035+.7*no)
 T=x[:,2]
 def stat(w):
  w=min(64,w)
  use=s[:,4,-w:]
  raw=s[:,1,-w:]
  n1=use.sum(1).clip(1)
  mean=(raw*use).sum(1)/n1
  var=(use*(raw-mean[:,None])**2).sum(1)/n1
  return mean,var**.5
 m3,s3=stat(3);m7,s7=stat(min(12,h));m16,s16=stat(max(8,min(22,2*h)));m48,s48=stat(max(16,min(64,3*h)))
 tr=b[:,-1,23]-b[:,0,23]
 ds=np.std(b[:,:,3]-b[:,:,6],axis=1)
 drift=np.std(b[:,-1,:]-b[:,0,:],axis=1)
 arr=np.array([
  np.log(.015+no),np.log(np.maximum(1,T/h)),x[:,6],x[:,7],x[:,8],
  np.tanh((m3-m7)/amp),np.tanh((m7-m16)/amp),np.tanh((m16-m48)/amp),
  np.log(.02+s7),np.log((.016+s7)/(.016+s48)),
  np.log((.02+s3)/(.02+s16)),np.tanh(tr/(amp+.027)),
  np.tanh((s[:,1,-1]-m3)/amp),
  np.tanh((s[:,1,-1]-m16)/(s16+.025)),
  np.tanh(abs(tr)/(amp+.022)),np.log(.02+ds),np.log(.03+drift),
  np.tanh((x[:,4]-8.30)*.60),np.minimum(3,np.abs(s[:,3,-1])/amp),
  np.log(.025+np.std(b[:,-1],axis=1))]).T
 return arr
def shape_features(style,h):
 n=len(style)
 x=style[:,None,:].repeat(h,axis=1)
 t=np.arange(1,h+1)/(h+.001)
 u=(t-.50)[None,:]+np.zeros((n,1))
 add=[u, u*np.abs(x[:,:,11]),u*x[:,:,1],u*x[:,:,0]]
 return np.concatenate((x,np.stack(add,axis=-1)),axis=-1)
def prob(X,pri,B):
 logit=X@B+np.log(np.maximum(.0001,pri))
 logit-=np.max(logit,axis=-1,keepdims=True)
 z=np.exp(logit);return z/z.sum(axis=-1,keepdims=True)
def fit_theta(X,P,prior,y,w,lam,priorB):
 w=w/np.maximum(1e-12,w.sum()); ni=X.shape[-1]; K=P.shape[-1]
 X=np.ascontiguousarray(X,dtype=float);P=np.ascontiguousarray(P,dtype=float);y=np.asarray(y,dtype=float)
 errv=P-y[:,None]
 def optimize(b):
  v=b.reshape(ni,K); wp=prob(X,prior,v)
  er=(wp*errv).sum(1)
  rt=np.sqrt(er*er+(.008**2)); tt=np.tanh(rt*.5)
  J=2*tt@w
  dv=w*(1-tt**2)*er/rt
  G=X.T@((dv[:,None]*(errv-er[:,None]))*wp)
  G+=2*lam*(v-priorB)
  J+=lam*np.sum((v-priorB)**2)
  return J,G.ravel()
 theta=minimize(optimize,priorB.ravel(),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8,'maxiter':74}).x.reshape(ni,K)
 return theta
def estimate(styles,parts,rs,w,lam,lfold=None):
 fi=np.array([FREQS.index(r['frequency']) for r in rs]);ci=np.array([CATS.index(r['category']) for r in rs])
 pri=np.array([w[f,c] for f,c in zip(fi,ci)])
 # Robust centers and scales estimated only on historical input contexts.
 xall=np.concatenate([styles[f] for f in set(styles)&set([p[-1] for p in parts])])
 mu=np.median(xall,axis=0);sc=np.maximum(.08,np.quantile(np.abs(xall-mu),.73,axis=0)+.07*xall.std(axis=0))
 xp=[];yp=[];wu=[];fp=[];pf=[];pg=[]
 for p,y,weights,f in parts:
  sx=np.arcsinh(np.clip((styles[f]-mu)/sc,-18,18))
  xx=np.zeros((len(rs),p.shape[1],sx.shape[1]+4))
  for h in set(r['horizon'] for r in rs):
   ids=[i for i,r in enumerate(rs) if r['horizon']==h]
   xx[ids,:h]=shape_features(sx[ids],h)
  valid=np.isfinite(y)&np.isfinite(p).all(-1)
  ix,st=np.nonzero(valid)
  xp.append(xx[ix,st]);yp.append(np.log(np.maximum(y[ix,st],1e-9)));fp.append(fi[ix]);wu.append(weights[ix])
  pf.append(np.log(np.maximum(p[ix,st],1e-9)));pg.append(pri[ix])
 X=np.concatenate(xp);Y=np.concatenate(yp);W=np.concatenate(wu);F=np.concatenate(fp);P=np.concatenate(pf);PR=np.concatenate(pg)
 B0=fit_theta(X,P,PR,Y,W,lam,np.zeros((X.shape[1],P.shape[1])))
 bf={}
 for f in sorted(set(F)):
  ids=F==f
  bf[int(f)]=fit_theta(X[ids],P[ids],PR[ids],Y[ids],W[ids],lam*(1.35+2500/max(500,ids.sum())),B0)
 return dict(mu=mu.tolist(),std=sc.tolist(),theta={str(f):v.tolist() for f,v in bf.items()})
def predict_gate(d,p,w,gcfg,fi):
 h=p.shape[1]
 z=stat_style(d,h)
 x=np.arcsinh(np.clip((z-np.array(gcfg['mu']))/np.array(gcfg['std']),-18,18))
 b=np.array(gcfg['theta'][str(fi)])
 fx=shape_features(x,h)
 wb=prob(fx,w[:,None,:],b)
 return wb
if __name__=='__main__':
 import argparse,json
 import stack as st
 import blendlocal as bl
 from common import *
 from dataset import get_db,get_indices
 pa=argparse.ArgumentParser()
 pa.add_argument('--names',default='local,nna,nnb,linA,gba');pa.add_argument('--tag',default='gate1')
 pa.add_argument('--lambda',dest='lam',type=float,default=.014)
 pa.add_argument('--folds',default='1,2,3,5,6');pa.add_argument('--evals',default='1,2,5,6')
 args=pa.parse_args()
 rs=read(); nms=args.names.split(','); fs=list(map(int,args.folds.split(',')));es=list(map(int,args.evals.split(',')))
 ds={}
 stls={}
 for k in fs:
  style=np.zeros((len(rs),20)); ds[k]={}
  for fi in range(4):
   d=get_db(fi);_,iv,_,_=get_indices(d,rs,k)
   d={n:v[iv] for n,v in d.items()}
   sx=stat_style(d,d['B'].shape[1]);style[d['idx']]=sx
   ds[k][fi]=d
  stls[k]=style
 def fn(fs,nested,evs):
  localnames=[k for k in bl.names if (OUT/f'{k}_1.npy').exists()]
  bs=bl.make_parts(rs,fs,localnames,nested)
  wl=bl.fit(bs,rs,localnames)
  def X(f,base):
   li=[]
   for n in nms:
    try:p=st.read_model(f,n,rs,base)
    except FileNotFoundError:p=base
    li.append(p)
   return np.stack(li,-1)
  parts=[(X(f,bl.infer(p,wl,rs)),y,ws,f) for p,y,ws,f in bs]
  w=st.solve(parts,rs,nms)
  pars=estimate(stls,parts,rs,w,args.lam)
  for f in evs:
   x=X(f,bl.infer(bl.loadp(f,localnames),wl,rs)); z=np.full(x.shape[:2],np.nan)
   for fi,d in ds[f].items():
    ix=d['idx'];h=d['B'].shape[1]
    W=np.array([w[fi,int(c)] for c in d['X'][:,1]])
    wb=predict_gate(d,x[ix,:h],W,pars,fi)
    z[ix,:h]=np.exp((np.log(np.maximum(x[ix,:h],1e-9))*wb).sum(-1))
   y=truth(rs,f)
   a=bl.infer(x,w,rs)
   print('gate',args.tag,'val',f,'nested',nested,report(z,y,rs),'stat',report(a,y,rs),flush=True)
   np.save(OUT/f'{args.tag}{"nested" if nested is not None else ""}_{f}.npy',z)
  return pars,w,wl,localnames
 for f in [1,5]:
  fn([i for i in fs if i in [2,3,6]],f,[f])
 pars,w,wl,locn=fn(fs,None,es)
 json.dump(pars,open('/tmp/gate.json','w'))
 st.write_config(nms,w,wl,locn)
