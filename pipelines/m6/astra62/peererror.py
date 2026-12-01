import numpy as np
from features import fix,cats
class Peers:
    def __init__(self,hist,h=20):
        self.ix=[];self.err=[];n=hist.r.shape[1];Z=fix(hist.stdret).clip(-6,6)
        for t in range(75,len(Z)-h,5):
            v=hist.v[t];r=hist.lp[t+h]-hist.lp[t];ok=np.isfinite(v*r);a=Z[max(0,t-350):t+1];wt=.5**(np.arange(len(a)-1,-1,-1)/100);cov=(a*wt[:,None]).T@a;sd=cov.diagonal().clip(1e-8)**.5;cor=cov/sd[:,None]/sd[None,:];eg,u=np.linalg.eigh(cor);f=u[:,-7:]*np.sqrt(eg[-7:].clip(.01));lv=fix(np.log(v/np.nanmedian(v))).clip(-3,2);vv=np.exp(lv)
            X=np.c_[np.ones(n),f,f*vv[:,None],lv,lv**2,lv**3];xx=X[ok];q=cats(r);Y=np.c_[(q-2)/1.42,((q-2)**2-2)/1.67]
            g=np.linalg.solve(xx.T@xx+np.eye(X.shape[1])*1.5,xx.T@Y[ok]);s=Y-X@g
            self.ix.append(t+h);self.err.append(s)
        self.ix=np.array(self.ix);self.err=np.stack(self.err)
    def score(self,t):
        ok=self.ix<=t;out={}
        for tau in [40,140,400,2000]:
            w=.5**((t-self.ix[ok])/tau);e=self.err[ok];mu=np.sum(fix(e)*w[:,None,None],axis=0)/(w@np.isfinite(e[:,:,0])+6)[:,None]
            out[str(tau)]=mu
        return out
def run():
    import pandas as pd
    from features import History
    a=np.load('/tmp/data.npz');ts=a['ts'];p=pd.read_csv('/task/prices.csv',index_col=0).ffill();h=Peers(History(p));A=[h.score(t) for t in ts];np.savez('/tmp/peererr.npz',**{k:np.stack([x[k] for x in A]) for k in A[-1]})
if __name__=='__main__':run()
