import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import ndtri

H=20

def slice_features(logp):
    # Each statistic at row t uses only observation rows <= t.
    P=logp.copy()
    R=P.diff()
    A=R.clip(-.30,.30)
    M=A.mean(axis=1)
    E=A.sub(M,axis=0)
    N=len(P)
    mat=[]; names=[]
    def add(k,v):
        d=v.to_numpy() if isinstance(v,(pd.DataFrame,pd.Series)) else np.asarray(v)
        if d.ndim==1: d=np.broadcast_to(d[:,None],P.shape)
        names.append(k);mat.append(d.astype(np.float32))
    def roll(v,h): return v.rolling(h,min_periods=max(3,h//3))
    for h in (5,10,20,40,60,120,252):
        mom = P.diff(h)
        rmom=roll(E,h).sum()
        add('mom'+str(h), mom)
        add('rmom'+str(h), rmom)
        if h<=120:
            ms=roll(M,h)
            add('market'+str(h), ms.sum())
            add('mstd'+str(h), ms.std())
        if h>=10:
            sd = roll(A,h).std()
            rsd=roll(E,h).std()
            add('sd'+str(h),sd)
            add('rsd'+str(h), rsd)
            add('sr'+str(h),rmom / (rsd*np.sqrt(h)+.004))
            beta=roll(A,h).cov(M).div(roll(M,h).var().clip(lower=1e-7),axis=0)
            add('beta'+str(h), beta)
            add('b_orth_sd'+str(h),np.sqrt((sd**2-beta.pow(2).mul(roll(M,h).var(),axis=0)).clip(lower=1e-8)))
        if h in (20,60,120,252):
            add('draw'+str(h),P-roll(P,h).max())
            add('mint'+str(h),P-roll(P,h).min())
            add('rev'+str(h),P-roll(P,h).mean())
            add('asc'+str(h),roll((A>0).where(A.notna()).astype(float),h).mean())
            add('div'+str(h),roll(E.abs(),h).mean().mean(axis=1))
        if h in (20,60,252):
            add('skew'+str(h),roll(E,h).skew().clip(-6,6))
            add('down'+str(h),np.sqrt(roll(A.clip(upper=0)**2,h).mean()))
            add('ac'+str(h),roll(E,h).corr(E.shift(1)).clip(-1,1))
    for h in (2,3,5,10,20,40):
        add('retlag'+str(h),P.shift(h-1).diff())
    for h in (10,35,90):
        add('ev'+str(h),np.sqrt((A**2).ewm(halflife=h,min_periods=5).mean()))
        add('erv'+str(h),np.sqrt((E**2).ewm(halflife=h,min_periods=5).mean()))
    add('life', np.log1p(P.notna().cumsum()))
    # Smooth peer predictions from backward-looking (market-adjusted) rolling correlations.
    er=E.to_numpy()
    arr={k:np.full(P.shape,np.nan,dtype=np.float32) for k in ('con','peerb','p5','p20','p60','p120','pdisp','rel5','rel20','rel60','pbread')}
    pm={h:P.diff(h).to_numpy() for h in (5,20,60,120)}
    br=roll(A,120).cov(M).div(roll(M,120).var().clip(lower=1e-7),axis=0).to_numpy()
    dr=roll(E,60).std().to_numpy()
    c=None
    for t in range(59,N):
        if c is None or t%5==4 or t==N-1:
            v=er[max(0,t-251):t+1]
            n=np.isfinite(v).sum(0)
            z=np.nan_to_num(v-np.nan_to_num(v).sum(0)/np.maximum(n,1))
            z=z/np.sqrt(1e-9+(z*z).sum(0))
            corr=z.T@z
            np.fill_diagonal(corr,0)
            corr[:,n<30]=0
            weights=np.maximum(corr-.17,0)**2
            c=weights/(weights.sum(1,keepdims=True)+1e-8)
            con=np.sort(corr,axis=1)[:,-6:].mean(1)
        arr['con'][t]=con
        arr['peerb'][t]=c@np.nan_to_num(br[t])
        arr['pdisp'][t]=c@np.nan_to_num(dr[t])
        arr['pbread'][t]=c@(pm[20][t]>0)
        for h in pm:
            v=pm[h][t]
            peer=(c@np.nan_to_num(v))/(c@np.isfinite(v)+1e-7)
            arr['p'+str(h)][t]=peer
            if h<=60: arr['rel'+str(h)][t]=v-peer
    for k,a in arr.items(): add(k,a)
    # Volatility innovations / market and beta interactions.
    for k,a in {
      'vr':roll(E,20).std()/roll(E,120).std(),
      'mvr':roll(M,20).std()/roll(M,120).std(),
      'ddm':M.cumsum()-roll(M.cumsum(),125).max(),
      'msr':roll(M,20).sum()/roll(M,60).std(),
      'macc':roll(M,10).sum()-.5*roll(M,40).sum(),
      'mbr':(P.diff(60)>0).mean(axis=1),
    }.items(): add(k,a)
    orig=list(zip(names,mat))
    for k,a in orig:
        if k.startswith(('market','mstd','div','retlag')) or k in ('mvr','ddm','msr','macc','mbr'): continue
        rr=rankdata(a,axis=1,nan_policy='omit')
        p=(rr-.5)/np.maximum(1,np.isfinite(a).sum(axis=1,keepdims=True))
        add(k+'_q',ndtri(p).clip(-3,3))
    return np.stack(mat,axis=-1), names

def actuals(logp,h=H):
    out=(logp.shift(-h)-logp).to_numpy()
    ranks=rankdata(out,axis=1,nan_policy='omit')
    counts=np.isfinite(out).sum(1,keepdims=True)
    U=(ranks-.5)/np.maximum(counts,1)
    c=np.where(np.isfinite(U), np.clip(np.floor(5*U),0,4),-1).astype(np.int8)
    return out,c,U

def packet(directory):
    from baseline import load_packet
    task,p=load_packet(directory)
    logp=np.log(p)
    x,names=slice_features(logp)
    y,c,u=actuals(logp)
    return dict(x=x,names=np.array(names),y=y,c=c,u=u,logp=logp.to_numpy(),dates=p.index.to_numpy().astype(str))

if __name__=='__main__':
    import argparse
    arg=argparse.ArgumentParser()
    arg.add_argument('--input',default='/task')
    arg.add_argument('--output',default='/tmp/panel0.npz')
    a=arg.parse_args()
    np.savez(a.output,**packet(a.input))
