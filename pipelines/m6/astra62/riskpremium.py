import numpy as np
from features import fix
def views(hist,t,v,c):
    z=fix(hist.stdret[1:t+1]).clip(-6,6);n=len(v);cov=c*np.outer(v,v);cor=c.mean(0)/np.sqrt(c.mean())
    out={};select=(v<np.quantile(v,.20))&(cor<.55)
    for name,w in [('M',np.ones(n)/n),('D',select/v)]:
        w=w/abs(w).sum().clip(1e-8);risk=np.sqrt(max(1e-12,w@cov@w));x=cov@w/risk;rs=np.sqrt((cov.diagonal()+cov.mean()-2*cov.mean(1)).clip(1e-10));view=(x-x.mean())/rs
        S=z@(v*w)/risk;raw=fix(hist.r[1:t+1])@w
        # fixed expected return vs fixed expected Sharpe across volatility regimes
        sh=np.log(max(.2,raw[-500:].std()/risk)).clip(-1.3,1.3)
        tr=.35*S[-21:].sum()/np.sqrt(21)+.40*S[-63:].sum()/np.sqrt(63)+.25*S[-126:].sum()/np.sqrt(126)
        short=.5*S[-5:].sum()/np.sqrt(5)+.5*S[-21:].sum()/np.sqrt(21)
        for nm,x in [('vol',sh),('trend',np.tanh(tr)),('short',np.tanh(short)),('prem',1.)]:out[name+nm]=x*view
    return out
def run():
    import pandas as pd
    from features import History
    from temporal import ev
    from evaluate import balance
    z=np.load('/tmp/prev5.npz');ts=z['ts'];w=z['w'];p=z['p'];V=z['V'];C=z['C'];fw=z['fw'];Y=z['Y'];hist=History(pd.read_csv('/task/prices.csv',index_col=0).ffill());G=[]
    for i,t in enumerate(ts):G.append(views(hist,t,V[i],C[i]))
    for k in G[-1]:
        v=np.stack([d[k] for d in G])
        for a in [.08,-.08]:
            pp=balance(p*np.exp(v[...,None]*(np.arange(5)-2)*a));print(k,a,ev(pp,w,Y,fw,ts)[0])
    np.savez('/tmp/rv6.npz',**{k:np.stack([d[k] for d in G]) for k in G[-1]})
if __name__=='__main__':run()
