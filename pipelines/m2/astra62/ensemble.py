from predict import getpred
from strategy import outer_weights,wmix
from hier import calc_hier,references,summarize_hier
from direct import direct_set
from season2 import smoothseason,detrendp,trading
from changepoint import change_set
from empiri import emp_set
from cohorts import cohort_set
import numpy as np
def panelpred(rows):
 ps=[];ws=[];idix={r['series_id']:i for i,r in enumerate(rows)}
 for r in rows:
  w=outer_weights(r);ws.append(w);p=getpred(r,[k for k in w if k.split('_')[0] not in ['rel','dir','cp','emp','co','phase','cal','ens1']])
  ps.append(p)
 for i,(r,p,w) in enumerate(zip(rows,ps,ws)):
  y=r['y'];s=r['season_length'];h=r['horizon'];g=r['sector']
  if any(k.startswith('rel_') for k in w):
   others=[calc_hier(y,a['y'],s,h,ps[idix[a['series_id']]]['ens1'],g) for a in references(rows,r) if len(a['y'])>=s+2]
   if others:p.update({'rel_'+k:v for k,v in summarize_hier(others,g).items()})
   else:p.update({k:p['ens1'] for k in w if k.startswith('rel_')})
  if any(k.startswith('dir_') for k in w):
   others=[a['y'] for a in rows if a['sector']==g and a['horizon']==h and a is not r and len(a['y'])>=len(y)]
   p.update(direct_set(y,s,h,others))
  if any(k.startswith('cp_') for k in w):p.update(change_set(y,s,h))
  if any(k.startswith('emp_') for k in w):p.update(emp_set(y,s,h))
  if any(k.startswith('co_') for k in w):p.update(cohort_set(y,s,h))
  if any(k.startswith(('phase','cal')) for k in w):
   lv=detrendp(p['ens1'],s,y);ds=smoothseason(y,s,h)
   cal=trading(y,s,h,(-(len(y)+h))%s)
   for k,v in ds.items():p[k+'1']=np.exp(lv+v+cal)
   p['cal']=p['ens1']*np.exp(cal)
  p['ens2']=wmix(p,w)
 return ps
