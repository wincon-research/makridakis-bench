import numpy as np
from season2 import smoothseason,detrendp
from local import decomp,seasonal
from annual import annual_set
from callatent import caljoint
def seasonr(y,s,h):
 z,t,idx,e=decomp(y,s);ss,f,sd=seasonal(z,t,idx,e,s,3.)
 eps=max(.012,sd);mu=[];sg=[];ne=[]
 for k in range(s):
  v=e[idx==k].copy();l=len(v)
  if not l:mu.append(0);sg.append(0);ne.append(0);continue
  tt=np.arange(l)-l+1;w=2**(tt/2.1)
  # local level and slowly evolving phase-specific slope with ridge priors
  A=np.c_[np.ones(l),tt-np.average(tt,weights=w)];sig2=min(2.5*eps**2,max(.33*eps**2,np.median(abs(np.diff(v)))**2 if l>1 else eps**2))
  prior=max(np.std(ss),eps*.65)**2
  iv=np.diag([1/prior,1/(.44*np.sqrt(prior)+.012)**2])*sig2
  b=np.linalg.solve((A.T*w)@A+iv,(A.T*w)@v)
  mu.append(b[0]);sg.append(b[1]);ne.append(-np.average(tt,weights=w))
 mus=np.array(mu);sg=np.array(sg);ne=np.array(ne);u=np.arange(1,h+1);k=(len(y)+u-1)%s
 ph=mus+sg*(ne+.78);ph-=ph.mean()
 return ph[k]+(u/s-.55)*sg[k]*.5
def fweights(r):
 g=r['sector'];d=r['descr'];w={'ens3':1.}
 if g=='pharmaceutical':
  if d.startswith('Industry'):w={'ens3':.48,'yr_shrunk_add':.20,'cal_plus':.20,'seasX':.12}
  else:w={'ens3':.40,'yr_shrunk_add':.14,'seasX':.31,'seasRecent':.15}
 if g=='automotive' and not d.startswith('Car model'):w={'ens3':.66,'yr_total_0.4':.24,'yr_shrunk_add':.10}
 if g=='controls':
  if 'International' not in d:
   if d.startswith('Trade'):w={'ens3':.45,'cal_plus':.30,'seasX':.25}
   elif d.startswith(('Fan','OEM')):w={'ens3':.56,'yr_const_add':.24,'cal_plus':.20}
   elif d.startswith('Residential'):w={'ens3':.85,'yr_damped_add':.15}
 if g=='paper':w={'ens3':.62,'yr_long_add':.16,'cal_plus':.22}
 return w
def newcand(r,p):
 y=r['y'];s=r['season_length'];h=r['horizon'];w=fweights(r)
 if any(k.startswith('yr_') for k in w):p.update(annual_set(y,s,h))
 if any(k in ['seasX','seasRecent'] for k in w):
  lv=detrendp(p['ens3'],s,y);p['seasX']=np.exp(lv+seasonr(y,s,h));p['seasRecent']=np.exp(lv+smoothseason(y,s,h)['phase_recent'])
def fourth_panel(rows,ps):
 groups={}
 for i,r in enumerate(rows):
  if r['season_length']==12:groups.setdefault((r['sector'],len(r['y']),r['horizon']),[]).append(i)
 for ii in groups.values():
  if not any('cal_plus' in fweights(rows[i]) for i in ii):continue
  cal=caljoint([rows[i] for i in ii])
  for i,v in zip(ii,cal):ps[i]['cal_plus']=ps[i]['ens3']*np.exp(.65*v)
 from strategy import wmix
 for r,p in zip(rows,ps):newcand(r,p);p['ens4']=wmix(p,fweights(r))
 return ps
