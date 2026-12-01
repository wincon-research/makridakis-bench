import numpy as np
from features import fix
from premia import unit
def hedges(c,n,kind):
    if kind=='prec':
        inv=np.linalg.inv(.93*c+.07*np.eye(n));return inv/inv.diagonal()
    eig,u=np.linalg.eigh(c);q=(u[:,-7:])@u[:,-7:].T;return (np.eye(n)-q)/(1-q.diagonal()).clip(.12)
class Dynamic:
    def __init__(self,hist):
        # vintage-by-vintage covariance filters: a spread earns tomorrow's return only
        # on a hedge selected based on past observations, not a retrospectively fitted hedge.
        r=hist.r;n=r.shape[1];self.S={k:np.full_like(r,np.nan) for k in ['prec','pca']}
        z=fix(hist.stdret).clip(-7,7);V=np.roll(hist.v,1,axis=0);simp=fix(np.expm1(r)/V).clip(-10,10)
        for start in range(64,len(z),12):
            a=z[max(1,start-520):start];wt=.5**(np.arange(len(a)-1,-1,-1)/90);cv=(a*wt[:,None]).T@a;sd=cv.diagonal().clip(1e-6)**.5;c=cv/sd[:,None]/sd[None,:];np.fill_diagonal(c,1)
            for k in self.S:
                E=hedges(c,n,k);vol=np.sqrt(np.sum(E*(c@E),axis=0)).clip(.12)
                self.S[k][start:start+12]=np.where(np.isfinite(r[start:start+12]),(simp[start:start+12]@E)/vol,np.nan)
    def weights(self,t,d):
        c=d['cor'];v=d['v'];n=len(v);out={}
        for k,obs in self.S.items():
            E=hedges(c,n,k);vol=np.sqrt(np.sum(E*(c@E),axis=0)).clip(.12)
            z=obs[64:t+1];s={}
            for L in (63,160,520,1600):
                y=z[-L:];m=fix(np.nanmean(y,axis=0));smooth=fix(np.nanmean(np.tanh(y),axis=0));clip=fix(np.nanmean(y.clip(-2.3,2.3),axis=0))
                # block score shrinks the influence of a single outlier month
                block=12;nb=len(y)//block
                blockmean=fix(np.nanmean(y[-nb*block:].reshape(nb,block,-1),axis=1));rob=np.tanh(blockmean*np.sqrt(block)).mean(0)/np.sqrt(block)
                s[str(L)+'avg']=m;s[str(L)+'rob']=.4*clip+.35*rob+.25*smooth
            s['rev']=-.35*fix(np.nanmean(z[-5:],axis=0))-.65*fix(np.nanmean(z[-16:],axis=0))
            s['skip']=s['160rob']-.20*s['63rob']+.20*s['rev']
            for name,mu in s.items():
                out[k+name]=unit((E@(mu/vol))*d['eligible']/v)
        return out
def run():
    import pandas as pd
    from features import History
    z=np.load('/tmp/data.npz');ts=z['ts'];cs=z['D'];vs=z['M'];hist=History(pd.read_csv('/task/prices.csv',index_col=0).ffill());dy=Dynamic(hist);r=fix(np.expm1(hist.r));P=[];W=[]
    for i,t in enumerate(ts):
        o=dy.weights(t,dict(v=vs[i],cor=cs[i],eligible=np.isfinite(hist.lp[t])));w=np.stack(list(o.values()),1);W.append(w.T);ret=r[t+1:t+21] if t+20<len(r) else np.zeros((20,100));P.append(ret@w)
    np.savez('/tmp/dyn.npz',w=W,p=P,keys=list(o),ts=ts)
if __name__=='__main__':run()
