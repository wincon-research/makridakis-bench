import numpy as np
from strategy import wmix
def third(r,p):
 d=r['descr'];g=r['sector']
 if g=='macroeconomic':return wmix(p,{'ens2':.44,'vblend':.56})
 if g=='automotive':
  if d.startswith('Car model'):w={'ens2':.64,'recon':.36}
  else:w={'ens2':.75,'pv_200_2_0.55':.25}
 elif g=='controls':
  if d.startswith('Trade'):w={'ens2':.80,'pv_200_2_0.55':.20}
  elif d.startswith(('Fan and','OEM ')):w={'ens2':.74,'recon':.26}
  else:w={'ens2':1.}
 elif g=='pharmaceutical' and d.startswith(('Commodity','Division')):
  w={'ens2':.73,'recon':.27}
 elif g=='paper':w={'ens2':.79,'curve_smooth_15_0':.21}
 else:w={'ens2':1.}
 return wmix(p,w)
def third_panel(rows,ps):
 from reconciliation import recon
 from curves import curve_set
 from panelvar import var_groups,panelvar
 rp=recon(rows,ps)
 for r,pr,q in zip(rows,ps,rp):
  pr.update(q)
  if r['sector']=='paper':pr.update(curve_set(r['y'],r['season_length'],r['horizon']))
 for ii in var_groups(rows):
  if rows[ii[0]]['sector'] not in ('automotive','controls'):continue
  for i,pv in zip(ii,panelvar([rows[i] for i in ii])):ps[i].update(pv)
 for r,p in zip(rows,ps):p['ens3']=third(r,p)
 return ps
