import numpy as np
from stats_models import stat_preds
from local_models import local_preds,CONFIGS
from tabular import features
LC=[('edge',1,12,.5,.9,.5),('edge',1,24,.5,.9,.5),('classic',1,24,.5,.9,.5),('edge',0,6,1.,.98,.5),('edge',1,6,.5,.98,.5),('edge',1,48,.5,.9,.5)]
def feats(y,h,m,cat,sp=None,lp=None):
 xx,s,bp=features(y,h,m,cat)
 if sp is None:sp=stat_preds(y,h,m)
 if lp is None:lp=local_preds(y,h,m,LC)
 ps=np.column_stack([sp,lp])/s
 # robust reference: custom baseline and ETS/logETS equally weighted
 base=.5*ps[:,0]+.25*ps[:,9]+.25*ps[:,14]
 eps=.001
 extra=np.column_stack([ps,ps/np.maximum(base[:,None],eps),np.std(ps,axis=1),np.median(ps,axis=1),np.min(ps,axis=1),np.max(ps,axis=1)])
 return np.column_stack([xx,extra]),s,base
