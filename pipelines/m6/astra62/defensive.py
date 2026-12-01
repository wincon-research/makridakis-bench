import numpy as np
from features import fix
from premia import unit
def calc(hist,t,d):
    c=d['cor'];v=d['v'];e=d['eligible'];n=len(c); cor=c.mean(0)/np.sqrt(c.mean())
    lv=np.log(v/np.median(v));score=lv+.22*cor
    # continuous weights for lower-volatility, non-equity-like block, using ONLY returns
    low=1/(1+np.exp(((score+.5)/.22).clip(-10,10)))*e
    # identifying the lowest-volatility sleeve with diversified duration/credit exposures
    z=fix(hist.stdret[1:t+1]).clip(-6,6);R=fix(hist.r[1:t+1]/v);a={}
    for l in (10,21,42,63,126,252,500,1500):
        r=z[-l:];a[l]=r.mean(0)*np.sqrt(min(t,l))/r.std(0).clip(.3)
    trend=.24*a[21]+.24*a[42]+.22*a[63]+.16*a[126]+.14*a[252]
    med=.45*a[63]+.30*a[126]+.25*a[252];fast=.45*a[10]+.55*a[21]
    sig={'trend':np.tanh(trend),'slow':np.tanh(med),'fast':np.tanh(fast),'base':.65+.35*np.tanh(a[1500]),'prem':.3+.7*np.tanh(trend),'switch':.4+.6*np.tanh(.65*a[126]+.35*a[42]),'curve':np.tanh(trend)-.5*np.tanh(fast)}
    out={}
    # continuous assignment downweights inverse ETFs and substitutes; CI within lower-vol assets only
    for k,w in [('l',low),('ll',low**2),('m',1/(1+np.exp(((abs(cor)-.53)/.10).clip(-12,12)))*e)]:
        # markowitz where assets with low affinity to the cluster have high uncertainty
        q=np.linalg.inv(c+np.diag(.18/(w+.001)**1.6));I=np.eye(n)
        for nm,s in sig.items():
            for cov in (0,1):
                w0=(q@s if cov else s*w)/v;out[f'{k}_{nm}_{cov}']=unit(w0*e)
    return out
def run():
    import pandas as pd
    from features import History
    z=np.load('/tmp/data.npz');ts=z['ts'];p=pd.read_csv('/task/prices.csv',index_col=0).ffill();hist=History(p);cs=z['D'];vs=z['M'];rr=p.pct_change(fill_method=None).values[1:];P=[];W=[]
    for i,t in enumerate(ts):
        d=dict(v=vs[i],cor=cs[i],eligible=np.isfinite(hist.lp[t]));o=calc(hist,t,d);w=np.stack(list(o.values()),1);W.append(w.T);ret=fix(rr[t:t+20]) if t+20<len(p) else np.zeros((20,100));P.append(ret@w)
    np.savez('/tmp/def.npz',w=W,p=P,ts=ts,keys=list(o))
if __name__=='__main__':run()
