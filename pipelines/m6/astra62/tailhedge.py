import numpy as np
from features import fix
def hedge(hist,t,v,c,w):
    # Evaluate the portfolio's own recent and historical losses on volatility-normalized
    # returns. Target rare downside risk that ordinary marginal-volatility hedges miss.
    Z=fix(hist.stdret[max(1,t-900):t+1]).clip(-8,8);X=w*v;n=len(v);w0=.5**(np.arange(len(Z)-1,-1,-1)/260);w0/=w0.sum()
    prior=.90*c+.10*np.eye(n);iv=np.linalg.inv(prior)
    out={}
    for L in [1,5]:
        cs=np.r_[np.zeros((1,n)),Z.cumsum(0)];a=(cs[L:]-cs[:-L])/np.sqrt(L);wt=w0[L-1:];wt=wt/wt.sum();a=a-wt@a
        ret=a@X;sd=np.sqrt(wt@(ret**2)).clip(1e-8);z=ret/sd
        for name,loss in [('loss',-z),('gain',z),('abs',abs(z))]:
            # empirical tail covariance gradient; subtract projection on whole portfolio
            k=(loss-.75).clip(0,2.5)**1.2;mw=wt*k;mw/=mw.sum().clip(1e-9)
            grad=a.T@(mw*ret);base=a.T@(wt*ret);scale=(mw@(ret**2))/(wt@(ret**2)).clip(1e-12)
            g=iv@(grad/scale.clip(.1)-base)
            # neutral changes: risk-normalize the adjustment before interpolation
            ratio=np.sqrt(max(1e-18,g@prior@g)/max(1e-18,X@prior@X));g/=max(.60,ratio)
            out[str(L)+name]=g/v
    return out
def run():
    import pandas as pd
    from features import History
    from temporal import ev
    z=np.load('/tmp/prev5.npz');ts=z['ts'];w=z['w'];p=z['p'];V=z['V'];C=z['C'];fw=z['fw'];Y=z['Y'];hist=History(pd.read_csv('/task/prices.csv',index_col=0).ffill());G=[]
    for i,t in enumerate(ts):G.append(hedge(hist,t,V[i],C[i],w[i]))
    for k in G[-1]:
        g=np.stack([d[k] for d in G])
        for coef in (.10,-.10,.22):
            W=w-coef*g;W*=abs(w).sum(1,keepdims=True)/abs(W).sum(1,keepdims=True);print(k,coef,ev(p,W,Y,fw,ts)[1])
    np.savez('/tmp/gh6.npz',**{k:np.stack([d[k] for d in G]) for k in G[-1]})
if __name__=='__main__':run()
