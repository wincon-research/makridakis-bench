import numpy as np
from ensemble_v1 import load_fitted,ml_predict
from harness import group
from adv import advanced
from gp_core import gaussian
from stat_core import external,fill,statistics
from panel import panel
from robust_states import models
from calibrate import quality,collapse,priors
from refine import postcase

def components(rows,fitted):
    ps=panel(rows,names=['panel_pool','panel_slow','panel_season','panel_local'])
    for i,r in enumerate(rows):
        y,s,h=r['y'],r['s'],r['horizon']
        q=quality(y,r)
        g=group(r)
        ext=['autoarima','hw']
        if r['s']<=4 or g=='paper-eu':ext.append('dampedets')
        if g=='macroeconomic':ext.append('arima_noseas')
        raw=external(y,s,h,ext)
        gps=['gp_s','gp_equal','gp_no']
        volatile=s==12 and q[0]>.235 and q[1]>.22
        if volatile:gps.append('gp_robust')
        if volatile or g=='automotive':gps.append('gp_mixrob')
        raw.update(gaussian(y,s,h,gps))
        raw.update(advanced(y,s,h,['condf','cond','level_flat','level_pers','ar_median','iidshort','iidtrim','condn']))
        regimes=['hmm2','hmmlocal','cp','rob_shrink','rob_recent']
        if volatile:regimes.append('hmm3')
        raw.update(models(y,s,h,regimes))
        pt,pn=ml_predict(r,fitted)
        raw.update(tabflat_shr=pt,nn_shr=pn)
        for name in ['panel_pool','panel_slow','panel_season','panel_local']:
            raw[name]=ps.get(i,{}).get(name,raw['condf'])
        yield i,r,q,raw

def all_predictions(rows,fitted):
    for i,r,q,raw in components(rows,fitted):
        pred=collapse(raw,r) @ priors(q,r,'risk')
        p=postcase(raw,pred,q,r,'normalplus')
        if not np.all(np.isfinite(p)):
            p=np.where(np.isfinite(p),p,np.median(fill(r['y'])[-r['s']:]))
        yield r,p
