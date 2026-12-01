import numpy as np
from evaluate import balance
def delta(p,w,v,c,k,W,M,mode=0):
    cv=(.94*c+.06*np.eye(len(v)))*np.outer(v,v);risk=lambda x:np.sqrt(max(1e-12,x@cv@x))
    S=[];mc=[];strength=[]
    for L in (1,3):
        kk=[k.index(f'{L}_{nm}_flow{q}') for nm in ('sl','lg') for q in (4,12)]
        wx=sum(W[:,i]/risk(W[:,i]) for i in kk); sw=wx/risk(wx)
        mu=np.mean([M[i] for i in kk],axis=0);fv=(sw@(mu*v))*np.sqrt(L)
        strength.append(np.clip((fv/.44)**.75,.2,2.2));S.append(sw);mc.append(mu*np.sqrt(L))
    # More short-lived events should have less risk than persistent delayed moves.
    amp=(.32*strength[0]+.68*strength[1]) if mode==0 else 1.
    sw=(S[0]*.30+S[1]*.70);sw/=risk(sw)
    ww=w+.18*amp*sw*risk(w);ww*=abs(w).sum()/abs(ww).sum()
    # Direct shift in expected excess return from lagged information; monthly horizon dilutes it
    rs=(cv.diagonal()+cv.mean()-2*cv.mean(0)).clip(1e-10)**.5
    a=(mc[0]*.50+mc[1]*.50)*v;view=((a-a.mean())/rs/np.sqrt(20)).clip(-.3,.3)
    implied=cv@sw;imp=(implied-implied.mean())/rs
    return ww,view,imp
def run():
    from temporal import ev
    import pandas as pd
    a=np.load('/tmp/prev7.npz');ts=a['ts'];p=a['p'];w=a['w'];fw=a['fw'];Y=a['Y'];V=a['V'];C=a['C'];q=np.arange(5)-2;R=np.load('/tmp/reversal8.npz');ix=np.searchsorted(R['ts'],ts);K=list(R['keys']);G=R['w'][ix];M=R['mu'][ix]
    for mode in [0,1]:
        W=[];Ms=[];I=[]
        for i in range(len(ts)):
            ww,m,imp=delta(p[i],w[i],V[i],C[i],K,G[i].T,M[i],mode);W.append(ww);Ms.append(m);I.append(imp)
        W=np.stack(W);Ms=np.stack(Ms);I=np.stack(I);rr=np.log1p(np.einsum('tij,tj->ti',fw,W))
        print('w',mode,ev(p,W,Y,fw,ts)[1], [round(rr[i::7].sum()/rr[i::7].std(ddof=1),2) for i in range(7)])
        for k,mu in [('raw',Ms),('view',I)]:
            for co in (.14,.50,-.14):print(k,co,ev(balance(p*np.exp(q*co*mu[...,None])),W,Y,fw,ts)[0])
        if mode==0:np.savez('/tmp/flo8.npz',w=W,m=Ms,i=I)
if __name__=='__main__':run()
