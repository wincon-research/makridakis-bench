from balances import group_balances
from recurring import rare
from harmonic import harmseas
from strategy import wmix
from season2 import detrendp
import numpy as np
def s2weights(r):
 d=r['descr'];g=r['sector']
 if g=='pharmaceutical':
  if not d.startswith('Industry'):return {'o1_1':.20,'rare_caut':.53,'bal_mix':.17,'bal_slow':.10}
  return {'o1_1':.82,'bal_mix':.18}
 if g=='automotive':return {'o1_1':.58,'harm_joint':.37,'bal_mix':.05}
 if g=='paper':return {'o1_1':.80,'bal_mix':.20}
 if d.startswith('International'):return {'o1_1':.16,'rare_best':.70,'rare_dyn':.14}
 if d.startswith(('OEM','Fan and')):return {'o1_1':.80,'harm_joint':.2}
 return {'o1_1':1.}
def stage2(rows,ps):
 bp=group_balances(rows,[p['o1_1'] for p in ps])
 for r,p,b in zip(rows,ps,bp):
  p.update(b)
  w=s2weights(r);y=r['y'];s=r['season_length'];h=r['horizon']
  if 'harm_joint' in w:p['harm_joint']=np.exp(detrendp(p['o1_1'],s,y)+harmseas(y,s,h)['harm_joint'])
  if any(k.startswith('rare_') for k in w):p.update(rare(y,s,h,p['o1_1']))
  p['o1_2']=wmix(p,w)
 return ps
