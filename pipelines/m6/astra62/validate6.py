from temporal import ev
from evaluate import balance
import numpy as np
def update(p,v):
    # Different priors for broad risk versus the lower-volatility defensive block;
    # shrink the estimated price of factor risk; do not replace idiosyncratic forecasts.
    mu=-.034*v['Mshort']-.020*v['Mtrend']-.012*v['Mvol']+.030*v['Dshort']+.015*v['Dtrend']
    return balance(p*np.exp(mu[...,None]*(np.arange(5)-2)))
def run():
    a=np.load('/tmp/prev5.npz');v=dict(np.load('/tmp/rv6.npz'));g=np.load('/tmp/gh6.npz');ts=a['ts'];p=a['p'];w=a['w'];Y=a['Y'];fw=a['fw']
    pp=update(p,v);ww=w+.085*(g['1gain']-g['1loss']);ww*=abs(w).sum(1,keepdims=True)/abs(ww).sum(1,keepdims=True);ret=np.log1p(np.einsum('tij,tj->ti',fw,ww))
    print(ev(pp,ww,Y,fw,ts),[round(ret[i::7].sum()/ret[i::7].std(ddof=1),2) for i in range(7)],len(ts))
    np.savez('/tmp/prev6.npz',ts=ts,p=pp,w=ww,Y=Y,fw=fw,C=a['C'],V=a['V'])
if __name__=='__main__':run()
