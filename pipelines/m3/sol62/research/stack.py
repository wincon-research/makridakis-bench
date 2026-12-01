from common import *
import blendlocal as bl
import argparse
def load(f,tag):return np.load(OUT/f'{tag}_{f}.npy')
def gm(st):
 return np.exp(np.nanmean(np.log(np.maximum(np.asarray(st),1e-9)),axis=0))
def read_model(f,n,rs,loc):
 if n=='local':return loc
 if n=='nna':return gm([load(f,'nnAe1'),load(f,'nnAe3')])
 if n=='nnb':return gm([load(f,'nnBe2'),load(f,'nnBe4'),load(f,'nnBe6')])
 if n=='nnc':return gm([load(f,'nnCe3'),load(f,'nnCe6'),load(f,'nnCe9')])
 if n=='nnd':return gm([load(f,'nnDe3'),load(f,'nnDe6'),load(f,'nnDe9')])
 if n in ('gba','gbb','gbc','gbtr'):
  name,opts={'gba':('gbA',[80,220,220,140]), 'gbb':('gbB',[80,150,150,150]), 'gbc':('gbC',[80,160,160,120]),'gbtr':('gbTr',[100,160,160,100])}[n]
  return np.array([load(f,f'{name}r{it}')[j] for j,it in enumerate([opts[FREQS.index(r['frequency'])] for r in rs])]) if False else choose(f,name,opts,rs)
 if n in ('gbg','gbh','gbhs','gbw'):
  if n=='gbhs':return load(f,'gbHS')
  tag={'gbg':'gbG','gbh':'gbH','gbw':'gbW'}[n]
  return choose(f,tag,[100,220,160,160] if n=='gbg' else [100,160,160,160],rs)
 if n=='kal':return gm([load(f,s) for s in ['ksoft','klog','kpow','kseason']])
 if n=='sf':return gm([load(f,s) for s in ['dot','stlets','ces','ceslog','ets','etslog','mf']])
 if n in ('sfth','sf2','sf3','sf4'):
  phases={'sfth':['th','thlog','dot','stlets'],'sf2':['thlog','dot'],'sf3':['th','thlog','dot'],'sf4':['dot','ets']}
  return gm([load(f,s) for s in phases[n]])
 if n=='gbm':return choose(f,'gbM',[55,100,55,160],rs)
 if n=='nce':return gm([load(f,'nnCe1'),load(f,'nnCe3'),load(f,'nnCe6')])
 if n=='mcMix':return gm([load(f,'mc2'),load(f,'mc4'),load(f,'mc5')])
 if n=='panel':return gm([loc,load(f,'peer_transfer'),load(f,'peer_weak')])
 return load(f,n)
def choose(f,name,opts,rs):
 y=truth(rs,f)
 out=np.full_like(y,np.nan)
 fi=np.array([FREQS.index(r['frequency']) for r in rs])
 for i,r in enumerate(opts):
  z=load(f,f'{name}r{r}');out[fi==i]=z[fi==i]
 return out
def solve(parts,rs,names,lam=.03,cl=.04):
 fi=np.array([FREQS.index(r['frequency']) for r in rs]);ci=np.array([CATS.index(r['category']) for r in rs])
 priors={'local':.25,'nna':.09,'nnb':.13,'nnc':.10,'nnd':.10,'gba':.24,'gbb':.20,'gbc':.20,'linA':.24,'linB':.17,'kal':.15,'sf':.10,'sfth':.08,'panel':.06,'gbtr':.13,'gbg':.25,'gbh':.19,'gbhs':.13}
 pr=np.array([priors.get(n,.13) for n in names]); pr=pr/pr.sum()
 wglobal=bl.compute(parts,np.arange(len(rs)),pr,lam)
 out={}
 for f in range(4):
  ids=np.flatnonzero(fi==f)
  wf=bl.compute(parts,ids,.35*wglobal+.65*pr,lam)
  out[f,-1]=wf
  for c in range(6):
   j=ids[ci[ids]==c]
   ww=cl*(1+65/max(12,len(j)))
   out[f,c]=(bl.compute(parts,j,.78*wf+.22*pr,ww) if len(j)>=23 else wf)
 return out
def fit_get(rs,fs,names,cval,evals,lam=.03,cl=.04):
 localnames=[k for k in bl.names if (OUT/f'{k}_1.npy').exists()]
 wl=bl.fit(bl.make_parts(rs,fs,localnames,cval),rs,localnames)
 parts=bl.make_parts(rs,fs,localnames,cval)
 def xall(f,base):
  ll=[]
  for name in names:
   try:p=read_model(f,name,rs,base)
   except FileNotFoundError:
    if f in evals:raise
    p=base
   ll.append(p)
  return np.stack(ll,-1)
 items=[]
 for x,y,w,f in parts:
  base=bl.infer(x,wl,rs)
  items.append((xall(f,base),y,w,f))
 w=solve(items,rs,names,lam,cl)
 out={}
 for f in evals:
  p=bl.infer(bl.loadp(f,localnames),wl,rs)
  x=xall(f,p)
  z=bl.infer(x,w,rs)
  if f:
   y=truth(rs,f)
   print('fold',f,'cut',cval,'ensemble',report(z,y,rs),'local',report(p,y,rs),flush=True)
   if f==1: bl.report2(z,y,rs,f)
  out[f]=z
 return w,wl,localnames,out
def write_config(names,w,wl,localnames):
 json.dump(dict(names=localnames,weights={f'{f},{c}':v.tolist() for (f,c),v in wl.items()}),open('/tmp/localmix.json','w'))
 json.dump(dict(names=names,weights={f'{f},{c}':v.tolist() for (f,c),v in w.items()}),open('/tmp/mix.json','w'))
 for f in range(4): print(FREQS[f],[(n,round(a,3)) for n,a in zip(names,w[f,-1])])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--names',default='local,nna,nnb,linA')
 p.add_argument('--folds',default='1,2,3,5,6');p.add_argument('--evals',default='1,2,3,5,6')
 p.add_argument('--lam',type=float,default=.034);p.add_argument('--cl',type=float,default=.045)
 p.add_argument('--tag',default='stack');args=p.parse_args()
 rs=read();nms=args.names.split(','); fs=list(map(int,args.folds.split(','))); evs=list(map(int,args.evals.split(',')))
 for f in [1,5]:
  _,_,_,out=fit_get(rs,[x for x in fs if x in (2,3,6)],nms,f,[f],args.lam,args.cl)
  np.save(OUT/f'{args.tag}nested_{f}.npy',out[f])
 w,wl,ln,ps=fit_get(rs,fs,nms,None,evs,args.lam,args.cl)
 write_config(nms,w,wl,ln)
 for f,p in ps.items():np.save(OUT/f'{args.tag}_{f}.npy',p)
