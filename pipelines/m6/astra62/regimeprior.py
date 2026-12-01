import numpy as np
from features import fix
def calc(hist,t,v,c):
    R=hist.r[1:t+1];n=len(v);z=fix(hist.stdret[1:t+1]).clip(-7,7);m=z.mean(1);low=(v<np.quantile(v,.30))&(c.mean(0)/np.sqrt(c.mean())<.6)
    b=z[:,low].mean(1) if sum(low)>1 else np.zeros(len(z))
    # Relative risk and market breadth, as observable at the forecast date
    vv=np.nanmedian(hist.v[1:t+1],axis=1);cov=c*np.outer(v,v);rs=np.sqrt((cov.diagonal()+cov.mean()-2*cov.mean(1)).clip(1e-10))
    bv=low/v;bv/=max(1e-8,bv.sum());mview=cov.mean(1);dv=cov@bv;dm=(mview-mview.mean())/rs/np.sqrt(cov.mean());dd=(dv-dv.mean())/rs/np.sqrt(max(1e-11,bv@cov@bv))
    out={};disp=z.std(1);corr=lambda x,y:np.mean((x-x.mean())*(y-y.mean()))/max(1e-6,x.std()*y.std())
    cs=np.cumsum(z,axis=0)
    for l in (42,126):
        d=m[-l:];q=b[-l:];ib=corr(d,q)-corr(m,b);vol=np.log(vv[-1]/np.nanmedian(vv[-500:]));asp=np.log(disp[-l:].mean()/disp.mean());skew=np.mean((d/d.std().clip(.1)).clip(-4,4)**3)
        # A long-duration selloff and stronger positive equity-duration correlation indicate a common-risk regime
        mtrend=np.tanh(d.sum()/np.sqrt(l));btrend=np.tanh(q.sum()/np.sqrt(l))
        univ=cs[-1]-cs[-min(l,len(cs))];breadth=np.mean(np.sign(univ))
        for name,s in [('cross',ib),('cross_tr',ib*btrend),('co_trend',btrend),('disp',asp),('skew',skew.clip(-2,2)),('breadth',breadth),('symmetric',mtrend*btrend)]:
            out[f'm{l}{name}']=s*dm;out[f'b{l}{name}']=s*dd
    return out
def run():
    import pandas as pd
    from features import History
    z=np.load('/tmp/data.npz');ts=z['ts'];V=z['M'];C=z['D'];hist=History(pd.read_csv('/task/prices.csv',index_col=0).ffill());A=[calc(hist,t,v,c) for t,v,c in zip(ts,V,C)];np.savez('/tmp/reg9.npz',**{k:np.stack([d[k] for d in A]) for k in A[-1]})
if __name__=='__main__':run()
