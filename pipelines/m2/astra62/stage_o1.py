import numpy as np
from strategy import wmix
from support import support
from yearly_gp import seasonal_gp
from season2 import detrendp
from latent import factor_groups,factor_models
from ordermix import order_set
def nextweights(r):
 g=r['sector'];d=r['descr']
 if g=='pharmaceutical':
  if d.startswith('Industry'):return {'ens5':.78,'fac_ss':.22}
  return {'ens5':.32,'gp_sparse':.43,'gp_changing':.25}
 if g=='automotive' and d.startswith('Car model'):return {'ens5':.80,'fac_ar':.20}
 if g=='controls':
  if d.startswith('International'):return {'ens5':.50,'ord_raw_2.5_1':.27,'ord_raw_7_4':.23}
  if d.startswith(('Fan and','OEM')):return {'ens5':.53,'fac_combo':.20,'gp_station':.27}
 return {'ens5':1.}
def stage1(rows,ps):
 for r,p in zip(rows,ps):p['ens5']=support(r,p)
 for ii in factor_groups(rows):
  if any(any(k.startswith('fac_') for k in nextweights(rows[i])) for i in ii):
   ds=factor_models([rows[i] for i in ii])
   for key,v in ds.items():
    for j,i in enumerate(ii):ps[i][key]=v[:,j]
 for r,p in zip(rows,ps):
  w=nextweights(r);y=r['y'];s=r['season_length'];h=r['horizon']
  if any(k.startswith('ord_') for k in w):p.update(order_set(y,s,h))
  if any(k.startswith('gp_') for k in w):
   lv=detrendp(p['ens5'],s,y)
   for k,v in seasonal_gp(y,s,h).items():p[k]=np.exp(lv+v)
  p['o1_1']=wmix(p,w)
 return ps
