from features import fix
from temporal import ev,pool
from portfolio import portmap
from evaluate import balance
from breadthguard import state,change
import numpy as np
def top(p,w,priorw,s,v,c,st,guard):
    q=np.arange(5)-2
    pp=balance(p*np.exp((q*q-2)*(.36*s['quarterrisk']+.12*s['quarterjumps'])[:,None]))
    w=pool(p,w,p,priorw,v,c,0,.22)[1]
    mu=-(.65*s['quartershock']+.35*s['yearshock'])
    wx=portmap(mu[:,None],dict(v=v,cor=c,eligible=(v>0)),shrink=.16)[:,0]
    cv=(.94*c+.06*np.eye(len(v)))*np.outer(v,v);sd=lambda x:max(1e-18,x@cv@x)**.5
    ww=w+.10*wx*sd(w)/sd(wx);ww*=abs(w).sum()/abs(ww).sum()
    if guard:
        a,b,shared,both,m=st;ww=change(ww,v,c,m,shared,.40,0)
    return pp,ww
def run():
    from features import History
    import pandas as pd
    z=np.load('/tmp/prev4.npz');p=z['p'];w=z['w'];ts=z['ts'];Y=z['Y'];fw=z['fw'];V=z['V'];C=z['C'];src=np.load('/tmp/data.npz');idx=np.searchsorted(src['ts'],ts);s={k:a[idx] for k,a in np.load('/tmp/events.npz').items()};hist=History(pd.read_csv('/task/prices.csv',index_col=0).ffill())
    for gd in (False,True):
        P=[];W=[]
        for i,t in enumerate(ts):
            st=state(hist,t,dict(v=V[i],cor=C[i]));pp,ww=top(p[i],w[i],w[max(0,i-1)],{k:v[i] for k,v in s.items()},V[i],C[i],st,gd);P.append(pp);W.append(ww)
        P=np.stack(P);W=np.stack(W)
        if gd:np.savez('/tmp/prev5.npz',p=P,w=W,fw=fw,ts=ts,C=C,V=V,Y=Y)
        r=np.log1p(np.einsum('tij,tj->ti',fw,W));print(gd,ev(P,W,Y,fw,ts),[round(r[k::7].sum()/r[k::7].std(ddof=1),2) for k in range(7)])
if __name__=='__main__':run()
