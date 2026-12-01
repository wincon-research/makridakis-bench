import numpy as np
from evaluate import balance
from features import fix
def confidence(hist,t,p,v,c):
    m=p@(np.arange(5)-2);R=hist.r[1:t+1];s=cv=c*np.outer(v,v);rs=(s.diagonal()+s.mean()-2*s.mean(0)).clip(1e-10)**.5
    out={}
    for L in (21,84,252):
        r=fix(R[-L:]).sum(0);x=(r-r.mean())/rs/L**.5
        agg=np.tanh((x@m)/max(1.e-12,abs(m).sum()))
        loc=np.tanh(x*np.tanh(4*m))
        out[L]=(.65*agg+.35*loc)
    return .3*out[21]+.45*out[84]+.25*out[252]
def run():
    from temporal import ev
    from features import History
    import pandas as pd
    hist=History(pd.read_csv('/task/prices.csv',index_col=0).ffill());a=np.load('/tmp/prev10.npz');ts=a['ts'];P=a['p'];W=a['w'];V=a['V'];C=a['C'];Y=a['Y'];fw=a['fw'];s=np.load('/tmp/rel11.npz');G=np.stack([confidence(hist,t,p,v,c) for t,p,v,c in zip(ts,P,V,C)])
    for j in (0,.36,-.36,.8):
        pp=balance(P*np.exp((-.12*s['drag']-.17*s['skew']+j*G[...,None]*s['odd']).clip(-1,1)));print(j,ev(pp,W,Y,fw,ts)[0],flush=True)
    np.save('/tmp/agr11.npy',G)
if __name__=='__main__':run()
