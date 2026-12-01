import numpy as np
from core import stats_parts
from cross import cross_groups

FAMILIES=['ridge','GP','ETS','baseline','cross']
# Fixed weak priors, adapted by causal model performance.
BASE_W=np.array([[.34,.25,.22,.02,.17],[.14,.35,.29,.13,.09]])

def models(hist,hs,ms,g):
    base=stats_parts(hist,hs,ms,g)
    cc=np.array(g)==0
    ca=cross_groups(hist,g,ms,hs,{'ptype':0,'pool':0,'lev':1.15,'lambda':1.6})
    cb=cross_groups(hist,g,ms,hs,{'tr':.65,'pool':.65,'pair':3,'half':36,'ptype':2,'noise':1})
    base['cross']=[ca[i] if cc[i] else cb[i] for i in range(len(hist))]
    return base

def meta_features(fi,P,hist):
    d=len(fi)
    x=np.stack([it[3][0] for it in fi])
    ff=x[:,0,22:]
    m=int(np.around(1 / x[0,0,0]))
    s=np.array([it[3][2] for it in fi])
    q=np.log(np.maximum(np.stack(P,axis=2),1e-12))
    mean=np.mean(q[:,:m,:],axis=1)
    sd=np.std(q[:,:m,:],axis=1)
    off=np.array([it[3][-1] for it in fi])
    base=np.stack([it[3][1] for it in fi])
    sc=np.array([it[3][3] for it in fi])
    off=off+np.log(sc)
    ff=np.column_stack([ff,(mean-off[:,None])/np.maximum(s[:,None],.015),sd/np.maximum(s[:,None],.015)])
    return np.clip(ff,-10,10).astype('f'), q.astype('f')
