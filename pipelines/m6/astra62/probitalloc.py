import numpy as np
from scipy.special import ndtri
def allocate(p,v,c):
    cov=c*np.outer(v,v);rs=(cov.diagonal()+cov.mean()-2*cov.mean(0)).clip(1e-12)**.5
    z=ndtri(p.cumsum(1)[:,:4].clip(.002,.998));mean=-.3*(z[:,1]+z[:,2])-.2*(z[:,0]+z[:,3]);mu=mean*rs/v
    cols=[]
    for shrink in (.12,.45):
        Q=np.linalg.inv((1-shrink)*c+shrink*np.eye(len(v)));x=Q@(mu-mu.mean());flat=1/v
        # Pure long-short risk direction has zero initial investment and is invariant to arbitrary common rank drift
        y=Q@mu;y-=Q@flat*(flat@y)/(flat@Q@flat)
        # Neutralize market beta instead (only bet within factor hedges)
        b=c@v;f=x-Q@b*(b@x)/(b@Q@b)
        for sig in (x,y,f):
            sig=sig.clip(-4*abs(sig).mean(),4*abs(sig).mean());cols.append(sig/v)
    return np.stack(cols,1)
def test():
    from calibration10 import score,blend
    from biasfit import corrected
    from temporal import ev
    a=np.load('/tmp/prev9.npz');ts=a['ts'];p=a['p'];y=a['Y'];V=a['V'];C=a['C'];w=a['w'];fw=a['fw'];f=np.load('/tmp/bias10.npz')['A'];pnew=[];sw=[]
    for i,t in enumerate(ts):
        q=score(*f[i]);pnew.append(corrected(p[i],q));sw.append(allocate(pnew[-1],V[i],C[i]))
    for i in range(6):
        for k in [.15,.40,1.]:
            W=np.stack([blend(ww,v,c,m[:,i:i+1],[k]) for ww,v,c,m in zip(w,V,C,sw)]);rr=np.log1p(np.einsum('tij,tj->ti',fw,W));print(i,k,ev(np.stack(pnew),W,y,fw,ts)[1],np.median([rr[j::7].sum()/rr[j::7].std(ddof=1) for j in range(7)]),flush=True)
if __name__=='__main__':test()
