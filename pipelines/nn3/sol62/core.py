import numpy as np
import warnings
from gp import predict_panel as gp_panel
from statfast import annual_prior,fitridge
from baseline import predict as basic
from features import fgroups

def raw_ets(x,h,m,short,fallback):
    from statsforecast.models import AutoETS
    if np.any(x<=0) or len(x)<max(8,m+1):
        return fallback
    sc=np.median(x)
    with warnings.catch_warnings():
      warnings.simplefilter('ignore')
      try:
        z=np.log(x) if short else x/sc
        p=AutoETS(season_length=m).forecast(z,h=h)['mean']
        p=np.exp(p) if short else p*sc
        if np.any(~np.isfinite(p)) or np.min(p)<=0: return fallback
        return np.clip(p,np.min(x)*.45,np.max(x)*2.25)
      except Exception:
        return fallback

def stats_parts(hist,hs,ms,groups=None):
    if groups is None: groups=fgroups(hist)
    ps={}; pm={}
    for m in set(ms):
        for g in np.unique(groups):
            xx=[x for x,gg,mm in zip(hist,groups,ms) if g==gg and m==mm]
            ps[g,m]=annual_prior(xx,m,.65)
            pm[g,m]=annual_prior(xx,m,0)[0] if g==0 else np.zeros(m)
    opts=[dict(rob=1.9),dict(trend_bias=-3),dict(trans=[1.])]
    gp=np.array([gp_panel(hist,hs,ms,[pm[g,m] for g,m in zip(groups,ms)],op) for op in opts],dtype=object) if len(set(hs))!=1 else np.stack([gp_panel(hist,hs,ms,[pm[g,m] for g,m in zip(groups,ms)],op) for op in opts])
    B=[]; R=[]; G=[]; E=[]
    for i,(x,h,m,g) in enumerate(zip(hist,hs,ms,groups)):
        base=basic(x,h,m)
        if np.any(x<=0) or len(x)<m+1:
            B.append(base); R.append(base); G.append(base); E.append(base); continue
        if g==0:
            r1=fitridge(x,h,m,None,.35,45,2.2,160,.3,.65,2.8,0.)
            r2=fitridge(x,h,m,None,.65,45,2.2,160,.3,.65,2.8,0.)
        else:
            r1=fitridge(x,h,m,ps[g,m],.65,72,1.,36.,0.,.8,2.5,.6)
            r2=fitridge(x,h,m,None,.65,45,.4,40.,.3,.65,2.8,0.)
        rg=np.sqrt(r1*r2)
        gg=np.exp(np.mean(np.log(np.stack(gp[:,i])),axis=0))
        ets=raw_ets(x,h,m,g==0,base)
        B.append(base); R.append(rg); G.append(gg); E.append(ets)
    return {'baseline':B,'ridge':R,'GP':G,'ETS':E}
