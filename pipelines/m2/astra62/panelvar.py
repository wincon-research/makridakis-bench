import numpy as np
from vector import bvar
from local import decomp,seasonal
from season2 import smoothseason
def panelvar(rr):
 # Cluster by common response timing, and estimate shared dynamics in seasonally adjusted units.
 h=rr[0]['horizon'];s=rr[0]['season_length']
 Y=[];S=[]
 for r in rr:
  z,t,idx,e=decomp(r['y'],s);ss,f,sig=seasonal(z,t,idx,e,s,2.9)
  shp=smoothseason(r['y'],s,h)['phase_mix']
  Y.append(np.exp(z-ss[idx]));S.append(np.exp(shp))
 n=min(len(y) for y in Y);Y=np.stack([y[-n:] for y in Y],axis=1)
 d=bvar(Y,h);ret=[]
 for i,ss in enumerate(S):
  ret.append({k.replace('bvar','pv'):v[:,i]*ss for k,v in d.items()})
 return ret
def var_groups(rows):
 groups={}
 for i,r in enumerate(rows):
  # Join contemporaneous, similarly scaled target types. A short launch series should not truncate the sector history.
  key=(r['sector'],len(r['y']),r['horizon'],r['descr'].startswith('Industry') if r['sector']=='pharmaceutical' else None)
  groups.setdefault(key,[]).append(i)
 return groups.values()
