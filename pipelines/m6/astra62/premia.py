import numpy as np
from features import fix
def unit(w):
    w=fix(w);return w/(np.abs(w).sum(axis=0)+1e-14)
def calc(hist,t,d):
    c=d['cor'];v=d['v'];ok=d['eligible'];n=len(v);sd=np.maximum(.0002,np.nanstd(hist.r[1:t+1],0));sd=np.where(np.isfinite(sd),sd,v)
    R0=np.expm1(hist.r[1:t+1]);R=fix(R0/v)
    # mean estimator scaled by risk at each time (managed returns); plain vs managed mixture
    Vhist=np.roll(hist.v[:t+1],1,axis=0)[1:];Z=fix(R0/Vhist).clip(-12,12);S={}; l0=max(0,t-500); EYE=np.eye(n)
    L=R[-500:];a=.5**(np.arange(len(L)-1,-1,-1)/140);cv=(L*a[:,None]).T@L/a.sum();s0=np.diag(cv).clip(.001)**.5;cv/=s0[:,None]*s0[None,:]
    corr=.65*c+.35*cv
    # realized managed returns in current factor portfolios. Smooth and shrink structural covariance for allocation
    for method in ('near','peers','risk','eigen'):
        idx=np.argsort(-(corr-2*EYE),axis=0);E=EYE.copy()
        if method in ('near','peers'):
            for i in range(n):
                ix=idx[:(1 if method=='near' else 5),i]
                E[ix,i]= -np.linalg.solve(corr[np.ix_(ix,ix)]+np.eye(len(ix))*.04,corr[ix,i])
        elif method=='eigen':
            lam,U=np.linalg.eigh(corr);E=U[:,::-1]
        else:
            q=np.linalg.inv(corr+EYE*.06);E=q/q.diagonal()
        ret=R@E; mz=Z@E
        vol=np.sqrt(np.sum(E*(corr@E),0)).clip(.08,15)
        for l in (63,240,620,2000):
            rl=ret[-l:];zl=mz[-l:];rm=fix(rl.mean(0));zm=fix(zl.mean(0));rs=rl.std(0).clip(.07);zs=zl.std(0).clip(.10)
            sh0=rm/rs;sh1=(.35*sh0+.65*zm/zs)
            for j,(sh,quality) in enumerate([(sh0,1.),(sh1,1.),(sh0,(1/vol).clip(.5,4)),(sh1,(1/vol).clip(.5,4))]):
                # allocating to orthogonal eigen factors equally vs residuals / vol tilts
                wg=(E@(sh.clip(-.6,.6)*quality/vol))/v
                S[f'{method}{l}_{j}']=unit(wg*ok)
    # min-var and tangency weighted mean with low shrinkage, unequal uncertainties (residual mean estimation)
    for sh in (.004,.04,.25):
        q=np.linalg.inv(corr*(1-sh)+np.eye(n)*sh)
        # priors: risk per asset should NOT be identical for clone funds, use first PCA for market
        meanhist=R.mean(0); managed=Z.mean(0)
        for k,x in [('emp',meanhist),('man',managed),('blend',.45*managed+.22*meanhist+.018),
                    ('risk',np.ones(n)),('mvol',1/v)]:
            S[f'{k}{sh}']=unit((q@x/v)*ok)
    return S
def run():
    from features import History
    import pandas as pd
    z=np.load('/tmp/data.npz');ts=z['ts'];lp=z['lp'];rr=np.expm1(np.diff(lp,axis=0));c=z['D'];v=z['M'];hist=History(pd.DataFrame(np.exp(lp)));P=[];W=[]
    for ii,t in enumerate(ts):
        d=dict(v=v[ii],cor=c[ii],eligible=np.isfinite(lp[t]));dic=calc(hist,t,d);w=np.stack(list(dic.values()),axis=1);W.append(w.T);ret=fix(rr[t:t+20]) if t+20<len(lp) else np.zeros((20,100));P.append(ret@w)
    np.savez('/tmp/prem.npz',w=W,p=P,keys=list(dic),ts=ts)
if __name__=='__main__': run()
