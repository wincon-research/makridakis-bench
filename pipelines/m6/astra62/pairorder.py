import numpy as np
from scipy.special import ndtr
from features import fix
class Pair:
    def __init__(self,hist,h=20):
        # Build past normalized pair-relative outcomes. At each pseudo-origin the
        # spread-risk estimator uses past returns only.
        n=hist.r.shape[1];I,J=np.triu_indices(n,1);self.n=n;self.I=I;self.J=J;self.ds=[];self.T=[];Z=fix(hist.stdret).clip(-6,6)
        for s in range(60,len(hist.lp)-h,6):
            v=hist.v[s];z=Z[max(1,s-290):s+1];wt=.5**(np.arange(len(z)-1,-1,-1)/75);cv=(z*wt[:,None]).T@z;sd=cv.diagonal().clip(1e-8)**.5;c=cv[I,J]/sd[I]/sd[J];den=np.sqrt((v[I]**2+v[J]**2-2*c*v[I]*v[J]).clip(2e-8))
            r=(hist.lp[s+h]-hist.lp[s])/np.sqrt(h);self.ds.append(((r[I]-r[J])/den).clip(-9,9).astype('float32'));self.T.append(s+h)
        self.T=np.array(self.T);self.ds=np.stack(self.ds)
    def calc(self,hist,t,v,c,h=20):
        ok=self.T<=t;xs=self.ds[ok];I,J=self.I,self.J;N=len(v);sd=np.sqrt((v[I]**2+v[J]**2-2*c[I,J]*v[I]*v[J]).clip(2e-8))
        mu=(.043*c.mean(0)/np.sqrt(c.mean())-.37*v)*v*np.sqrt(h);dr=(mu[I]-mu[J])/sd
        def reduce(x):
            return (np.bincount(I,x,minlength=N)-np.bincount(J,x,minlength=N))/N
        pw=np.exp(7*(c[I,J]-.85)).clip(.002,4);den=(np.bincount(I,pw,minlength=N)+np.bincount(J,pw,minlength=N)).clip(.01)
        pred=lambda x:(np.bincount(I,x*pw,minlength=N)-np.bincount(J,x*pw,minlength=N))/den
        out={};out['gauss']=reduce(ndtr(dr)-.5)
        for k,hl in [('slow',850),('fast',200)]:
            w=(.5**((t-self.T[ok])/hl)).astype('float32')[:,None];n=np.sum(np.isfinite(xs)*w,0).clip(1);m=np.nansum(xs*w,0)/n
            # A soft sign estimate of the predictive ordering probability at the physical drift
            yc=xs-m.astype('float32'); uncertainty=n/(n+18)
            for name,shift in [('shape',dr),('overall',.72*dr+.28*m)]:
                y=yc+shift.astype('float32');pr=np.nansum(np.clip(.50+1.6*y,0,1)*w,0)/n
                out[k+name]=reduce((pr-ndtr(dr))*uncertainty)
                out['peer'+k+name]=pred((pr-ndtr(dr))*uncertainty)
        return out
def run():
    import pandas as pd
    from features import History
    z=np.load('/tmp/data.npz');ts=z['ts'];V=z['M'];C=z['D'];h=History(pd.read_csv('/task/prices.csv',index_col=0).ffill());p=Pair(h);O=[p.calc(h,t,v,c) for t,v,c in zip(ts,V,C)]
    np.savez('/tmp/pair8.npz',**{k:np.stack([x[k] for x in O]) for k in O[0]})
if __name__=='__main__':run()
def correct(p,s):
    from evaluate import balance
    q=np.arange(5)-2
    innovation=p@q/5-s['gauss']-s['slowoverall']
    v=.18*innovation+.26*(s['fastoverall']-s['slowoverall'])+.18*(s['peerfastoverall']-s['peerslowoverall'])
    return balance(p*np.exp(v[...,None]*q))
