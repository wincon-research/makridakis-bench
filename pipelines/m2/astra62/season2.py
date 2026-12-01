import numpy as np, calendar
from scipy.special import logsumexp
from local import robust_line,decomp,seasonal
from functools import lru_cache
def smoothseason(y,s,h):
 z,t,idx,e=decomp(y,s);n=len(z);ss,fac,noise=seasonal(z,t,idx,e,s,3.)
 ds=e-ss[idx];noise=max(.001,np.sqrt(np.mean(np.minimum(ds**2,(3.*max(.001,np.median(abs(ds))))**2))))
 # robustify single concentrated shocks but not phase-consistent responses
 bound=max(2.7*noise,.02); ee=np.copy(e)
 if n>2*s:
  for j in range(s):
   ii=idx==j;mu=np.median(e[ii]);ee[ii]=np.clip(ee[ii],mu-bound,mu+bound)
 m0=np.mean(ee);ee-=m0
 sc=max(np.std(ss),noise*.65)
 fut=n+np.arange(h);pred=np.zeros(h);eprofile=np.zeros(s);row=[]
 for k in range(s):
  v=ee[idx==k];l=len(v);tt=np.arange(l)-l+1
  if l==0:row.append((0.,0.));continue
  one=np.ones(l);mat=np.eye(l)*noise**2
  opt=[];scores=[]
  # independent mixture per phase; empirical evidence for recent shift vs persistent effects
  def bf(C,cv,pr):
   ch=np.linalg.cholesky(mat+C);q=np.linalg.solve(ch,v)
   b=cv@np.linalg.solve(ch.T,q);scor=-np.log(np.diag(ch)).sum()-.5*q@q+np.log(pr)
   opt.append(b);scores.append(scor)
  A=sc**2*one[:,None]*one
  for mult,p0 in [(0.,.16),(.45,.12),(1.0,.2),(2.3,.12)]:
   cv=sc**2*mult**2*one;bf(A*mult**2,np.stack([cv,cv]),p0)
  # recent change in level for this phase. linear/random walk across years with limited extrapolation.
  if l>=3:
   for j in range(1,l):
    ind=(tt>=tt[j]).astype('d');v1=sc**2*(one+ind*2.0)
    bf(A+sc**2*2.*np.outer(ind,ind),np.stack([v1,v1]),.22/(l-1))
  t0=tt-tt.mean();t0=t0/max(2.,t0.std()*2)
  for mult,p0 in [(.6,.12),(1.6,.06)]:
   cv0=sc**2*(one+mult**2*t0*t0[-1]);cv1=sc**2*(one+mult**2*t0*(t0[-1]+.68/max(2.,tt.std()*2)))
   bf(A+sc**2*mult**2*np.outer(t0,t0),np.stack([cv0,cv1]),p0)
  w=np.exp(scores-logsumexp(scores));a,b=w@np.array(opt);row.append((a,b))
 row=np.array(row);row-=row.mean(0)
 ar=np.array([row[i%s,1]+min(1.,(i-n)/s)*(row[i%s,1]-row[i%s,0]) for i in fut])
 # alternative kernel estimates: recency-weighted and shrink phase with consistency
 wf=2**((t-n)/s/1.35);mu=[];pen=[]
 for j in range(s):
  mask=idx==j;v=ee[mask];w=wf[mask];m=np.average(v,weights=w) if len(v) else 0.;m2=0. if len(v)<2 else np.average((v-m)**2,weights=w)
  eff=w.sum()**2/(w@w+1e-8);shrink=1/(1+.45*(noise**2*.7+.3*m2)/(sc**2*max(1.,eff)+1e-9))
  mu.append(m*shrink);pen.append(.45*m2)
 mu=np.array(mu);mu-=mu.mean();pen=np.array(pen);pen-=pen.mean()
 return {'phase_bayes':ar,'phase_recent':mu[fut%s],'phase_mix':(.46*(mu-pen)[fut%s]+.54*ar)}
def detrendp(p,s,z=None):
 # Forecast two endpoints with same phase. Estimate per-season growth before filtering phase.
 h=len(p);lf=np.log(p);t=np.arange(h);d=h-s
 if d>0:b=np.median(lf[s:]-lf[:-s])/s
 else:
  b=np.median(np.log(z[-s:])-np.log(z[-2*s:-s]))/s if z is not None and len(z)>=2*s else 0.
 b=np.clip(b,-1/s,1/s);xp=lf-b*t;ph=np.array([np.mean(xp[k::s]) for k in range(min(s,h))]);ph-=ph.mean()
 return lf-ph[t%len(ph)]
# derive a calendar basis from phase and candidate initial weekday/leap-year offset. No external dates/targets.
@lru_cache(None)
def calendar_grid(m0,n):
 import datetime
 grids=[];seen=set()
 for year in range(1972,2000):
  jan=datetime.date(year,1,1);key=(jan.weekday(),year%4); 
  if key in seen:continue
  seen.add(key);gs=[]
  for i in range(n):
   q,m=divmod(m0+i,12);first=datetime.date(year+q,m+1,1);w=first.weekday();days=calendar.monthrange(year+q,m+1)[1]
   counts=np.array([days//7+(((d-w)%7)<days%7) for d in range(7)])
   gs.append(counts)
  grids.append(gs)
 return np.array(grids,float)
def trading(y,s,h,offset):
 if s!=12:return np.zeros(h)
 z,t,idx,e=decomp(y,s);n=len(y);ss,fac,noise=seasonal(z,t,idx,e,s,4.)
 noise=max(.01,noise)
 # month index of start of record supplied by full horizon end in December
 B=calendar_grid(int(offset),n+h).copy()
 for k in range(s):
  ii=t%s==k
  if ii.any():B[:,np.arange(n+h)%s==k,:]-=np.mean(B[:,np.where(ii)[0],:],axis=1)[:,None,:]
 # Likelihood on high-frequency residual net of moving level and month means
 v=e.copy()
 for k in range(s):
  ii=idx==k
  if ii.any():v[ii]-=np.mean(v[ii])
 v=np.clip(v,-3*noise,3*noise)
 probs=[];pred=[]
 for b in B:
  x=np.stack([b[:,:5].sum(1),b[:,5],b[:,6]],1)
  X=x[:n];p0=np.array([.038,.012,.006]);Cp=np.diag([.017**2,.014**2,.016**2]);ih=np.linalg.inv(Cp)
  Q=X.T@X/noise**2+ih;sol=np.linalg.solve(Q,X.T@v/noise**2+ih@p0)
  err=v-X@sol;prob=-.5*(err@err/noise**2+(sol-p0)@ih@(sol-p0)+np.linalg.slogdet(Q@Cp)[1]);probs.append(prob);pred.append(x[n:]@sol)
 probs=np.array(probs);pbase=-.5*(v@v)/noise**2
 w=np.exp((probs-logsumexp(probs/1.6)*1.6)/1.6);prob_cal=.7/(.7+.3*np.exp(np.clip((pbase-np.mean(probs))*.25,-10,10)))
 return (w@np.array(pred))*prob_cal
