import numpy as np
from harness import group
from stat_core import logscale
from adv import decomp

def risk_refinement(r,q,raw,p,volatility=0., seasonal=0., mode='gp'):
    s=r['s'];g=group(r);sc,scale,late,drift,rel=q
    if s==12:
        u=np.clip((sc-.235)/.245,0,1)*np.clip((scale-.22)/.285,0,1)
        if u>0 and volatility and 'gp_robust' in raw:
            base=raw['gp_robust']
            if mode=='rob' and 'filter_rob' in raw:
                base=.68*base+.18*raw['filter_rob']+.14*raw['burst_shift']
            elif mode=='burst':
                base=.63*base+.37*raw['burst_fast']
            elif mode=='mix':
                base=.76*base+.24*raw['hmm3']
            p=(1-u*volatility)*p+u*volatility*base
        if seasonal and g=='controls' and rel>.57 and sc>.09 and drift<.33:
            z,_,_=logscale(r['y'])
            a=decomp(z,s)[0]
            vs=np.std(a)
            w=np.clip((vs-.19)/.63,0,1)*np.clip((.33-drift)/.23,0,1)
            if w>0:
                p=p*(1-seasonal*w)+(seasonal*w)*(.50*raw['hmmlocal']+.30*raw['ar_median']+.20*raw['condn'])
    return p
