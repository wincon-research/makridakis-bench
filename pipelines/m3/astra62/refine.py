from calibrate import make,fit
from shape import shape
import numpy as np
def features(rs,d,p):
    annual=np.array([r['frequency']=='YEARLY' for r in rs])
    x0=make(rs,d,p,1)*annual[:,None,None]
    return np.concatenate([shape(rs,d,p)*.78,x0],2)
def correction(rs,d,p,b):
    val=features(rs,d,p)@np.asarray(b)
    shrink=np.array([{'MONTHLY':.64,'QUARTERLY':.40,'OTHER':.58,'YEARLY':.86}.get(r['frequency'],.5) for r in rs])
    return np.exp(shrink[:,None]*np.clip(val,-.22,.22))
