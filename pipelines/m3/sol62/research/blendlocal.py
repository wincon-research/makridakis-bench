from common import *
from local import LOCAL_NAMES
from scipy.optimize import minimize
names=['base']+list(LOCAL_NAMES)
def loadp(f,names):
 return np.stack([np.load(OUT/f'{s}_{f}.npy') for s in names],axis=-1)
def report2(p,y,rs,fold):
 n,hm=y.shape
 pp=np.nan_to_num(p); valid=np.isfinite(y)
 denominators=np.array([np.mean(np.abs(v[m:]-v[:-m])) if len(v)>m else np.nan for v,m in [(split(r,fold)[0],r['season_length']) for r in rs]])
 rr=np.nansum(np.where(valid,np.abs(p-y)/np.maximum(np.abs(y),1e-9),np.nan),axis=1)/np.sum(valid,1)*100
 err=np.nansum(np.abs(p-y),1)/np.sum(valid,1)
 good=(np.isfinite(denominators))&(denominators>0)
 print('MAPE',rr.mean(),'sMASE',np.mean(err[good]/denominators[good]),'coverage',good.mean())
def compute(parts,idx,pprior,lam=.08):
 xx=[];yy=[];ww=[]
 for (x,y,w,f) in parts:
  ii=np.isfinite(y[idx])&np.all(np.isfinite(x[idx]),-1)
  seqw=w[(idx,)]
  ww.append(np.broadcast_to(seqw[:,None],ii.shape)[ii])
  xx.append(np.log(np.maximum(x[idx][ii],1e-9)))
  yy.append(np.log(np.maximum(y[idx][ii],1e-9)))
 x=np.concatenate(xx);y=np.concatenate(yy);w=np.concatenate(ww);w=w/w.sum()
 if len(y)<10:return pprior
 # Center subspace for projected optimization and use mild quadratic regularization.
 x=x-y[:,None]; x=np.ascontiguousarray(x)
 def obj(b):
  e=x@b
  a=np.sqrt(e*e+(.008**2)); tan=np.tanh(a/2)
  v=(2*tan)@w
  g=(w*(1-tan**2)*e/a)@x
  v+=lam*np.sum((b-pprior)**2);g+=2*lam*(b-pprior)
  return v,g
 b=minimize(obj,pprior,jac=True,method='SLSQP',bounds=[(0,1)]*x.shape[-1],constraints=[dict(type='eq',fun=lambda v:v.sum()-1,jac=lambda v:np.ones_like(v))],options={'maxiter':130,'ftol':1e-10}).x
 b[b<.002]=0
 return b/b.sum()
def fit(parts,rs,names,la=.08,lc=.12,minc=25):
 fi=np.array([FREQS.index(r['frequency']) for r in rs])
 ci=np.array([CATS.index(r['category']) for r in rs])
 pr=np.zeros(len(names))
 prefer=['lt','ltrec','lets','localavg','diverse','smoothtrend','rrtheta','base','fastETS','box','drift','locadaptive','lridge','filt_ar']
 for name in prefer:
  if name in names:pr[names.index(name)]=1
 if pr.sum()==0:pr[:]=1
 pr/=pr.sum()
 b0=compute(parts,np.arange(len(rs)),pr,la)
 r={}
 for f in range(4):
  ind=np.flatnonzero(fi==f)
  p=compute(parts,ind,.6*b0+.4*pr,la)
  r[(f,-1)]=p
  for c in range(6):
   j=ind[ci[ind]==c]
   r[(f,c)]=compute(parts,j,p,lc*(1+60/max(18,len(j)))) if len(j)>=minc else p
 return r
def make_parts(rs,fs,names,max_cut=None):
 allp=[]
 for f in fs:
  x=loadp(f,names); y=truth(rs,f)
  if max_cut is not None:
   for i,r in enumerate(rs):
    h=r['horizon']; cut=max(1,len(r['y'])-back(h,f)); needed=max(1,len(r['y'])-back(h,max_cut))
    y[i,max(0,needed-cut):]=np.nan
  cut=np.array([len(split(r,f)[0]) for r in rs])
  w=np.array([1./r['horizon'] for r in rs])*np.minimum(1,np.maximum(.3,(cut-2)/7))
  allp.append((x,y,w,f))
 return allp
def infer(p,w,rs):
 M=np.array([w[(FREQS.index(r['frequency']),CATS.index(r['category']))] for r in rs])
 a=np.nan_to_num(p)
 return np.exp((np.log(np.maximum(a,1e-9))*M[:,None,:]).sum(-1))
if __name__=='__main__':
 rs=read()
 names=[k for k in names if (OUT/f'{k}_1.npy').exists()]
 for la,lc in [(0.03,.06),(.08,.12),(.16,.25),(.30,.5)]:
  w=fit(make_parts(rs,[2,3,6],names,1),rs,names,la,lc)
  for f in [1,5]:
   y=truth(rs,f); x=loadp(f,names); p=infer(x,w,rs)
   print(la,lc,'val',f,report(p,y,rs),'base', report(x[:,:,names.index('base')],y,rs) if 'base' in names else 'na')
 w=fit(make_parts(rs,[1,2,3,5,6],names),rs,names)
 for f in [1,2,3,5,6]:
  y=truth(rs,f);x=loadp(f,names);p=infer(x,w,rs)
  print('all',f,report(p,y,rs))
  np.save(OUT/f'mixloc_{f}.npy',p)
 for f in range(4):
  print(FREQS[f],[(name,round(a,3)) for name,a in zip(names,w[f,-1]) if a>.02])
 json.dump(dict(names=names,weights={str(f)+','+str(c):v.tolist() for (f,c),v in w.items()}),open('/tmp/localmix.json','w'))
