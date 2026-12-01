import numpy as np
from features import fix
from portfolio import portmap
def candidates(hist,t,d):
    z=fix(hist.stdret[1:t+1]).clip(-6,6);c=d['cor'];v=d['v'];N=len(v);out={}
    # Estimate non-time-reversibility in the return process, separating prevailing
    # lead/lag flow from symmetric autocorrelation and common market persistence.
    for L in (1,3):
        a=np.r_[np.zeros((1,N)),z.cumsum(0)];x=(a[L:]-a[:-L])/np.sqrt(L)
        # use overlap separated by L days
        x0=x[:-L];x1=x[L:];wt=.5**(np.arange(len(x0)-1,-1,-1)/480);wt/=wt.sum()
        xx=x0-wt@x0;yy=x1-wt@x1;G=(xx*wt[:,None]).T@yy
        A=(xx*wt[:,None]).T@xx;e,U=np.linalg.eigh(A);ec=e.clip(.001)
        for nm,ridge in [('sl',.55),('lg',2.)]:
            inv=(U*(1/np.sqrt(ec+ridge)))@U.T; F=inv@G@inv
            for typ,H in [('flow',(F-F.T)*.5),('sym',(F+F.T)*.5)]:
                u,s,vt=np.linalg.svd(H,full_matrices=False);pc=(x[-1]-wt@x0)@inv@u
                B=vt@(U*np.sqrt(ec+ridge))@U.T
                # Isolate dominant lead-lag blocks. Shrink noise dimensions smoothly.
                for k in (4,12):
                    damp=np.exp(-np.arange(N)/k)
                    mu=(pc*s*damp)@B
                    out[f'{L}_{nm}_{typ}{k}']=mu
    keys=list(out);w=portmap(np.stack(list(out.values()),1),d,shrink=.14);return keys,w,out
def run():
    import pandas as pd
    from features import History
    p=pd.read_csv('/task/prices.csv',index_col=0).ffill();hist=History(p);z=np.load('/tmp/data.npz');ts=z['ts'];V=z['M'];C=z['D'];r=fix(np.expm1(hist.r[1:]));P=[];W=[];M=[]
    for i,t in enumerate(ts):
        d=dict(v=V[i],cor=C[i],eligible=np.isfinite(hist.lp[t]));k,w,m=candidates(hist,t,d);W.append(w.T);M.append(list(m.values()))
        R=r[t:t+20] if t+20<len(p) else np.zeros((20,100));P.append(R@w)
    np.savez('/tmp/reversal8.npz',p=P,w=W,mu=M,ts=ts,keys=k)
if __name__=='__main__':run()
