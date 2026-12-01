import numpy as np
from features import fix
def construct(hist,t,d):
    prices=hist.lp;v=d['v']; c=d['cor']; n=len(c); elig=d['eligible']; scale=np.sqrt
    ret=np.diff(prices[max(0,t-520):t+1],axis=0); R=fix(ret/v)
    Sm={}
    # fitted replicating peer baskets. Fit covariance hedge excluding own asset.
    for l in (126,504):
        Z=R[-l:]; lenz=len(Z); cov=(Z-Z.mean(0)).T@(Z-Z.mean(0))/lenz; diag=cov.diagonal().clip(.01,100)
        corr=cov/scale(diag*diag[:,None]); corrind=np.argsort(-(corr-np.eye(n)*2),axis=0)
        for mode in ('pair','peers','inv','pca'):
            b=np.zeros((n,n))
            if mode in ('pair','peers'):
                for i in range(n):
                    ix=corrind[:(1 if mode=='pair' else 6),i]
                    b[ix,i]=np.linalg.solve(cov[np.ix_(ix,ix)]+np.diag(diag[ix])*.07,cov[ix,i])
            if mode=='inv':
                inv=np.linalg.inv(cov+np.diag(diag)*.08);b=-inv/inv.diagonal();np.fill_diagonal(b,0)
            if mode=='pca':
                _,u=np.linalg.eigh(corr);pr=(u[:,-10:])@u[:,-10:].T
                b=pr/(1-pr.diagonal()).clip(.05);np.fill_diagonal(b,0);b=b*scale(diag[None,:]/diag[:,None])
            E=np.eye(n)-b;diff=Z@E
            rv=diff.std(0).clip(.02); level=np.cumsum(diff,axis=0)
            # estimate residual persistence via variance ratios short/long, OU speed empirical
            vari={j:np.nanmean((level[j:]-level[:-j])**2,axis=0)/j/rv**2 for j in (5,20,60)}
            ratio=(.4*vari[5]+.4*vari[20]+.2*vari[60]).clip(.25,2)
            # out-of-sample mean reversion; avoid in-sample property of estimated coefficients
            scores={}
            for h in (5,21,63,lenz):
                dl=(level[-1]-level[-h:].mean(0))/scale(h/3)/rv
                scores[str(h)]= -dl.clip(-3,3)
            for k in ('21','63',str(lenz)):
                s=scores[k] if k==str(lenz) else (scores[k]+scores['5'])*.5
                # quality weights by correlation, variance ratio, stability, availability
                for j,q in [(0,1),(1,((1.18-ratio).clip(.03,.85))),(2,(1.24-ratio).clip(.02,1)/rv.clip(.14)**1.5)]:
                    w0=(s*q/rv.clip(.14))*elig
                    w=E@w0/v; w[~elig]=0
                    k0=f'{mode}{l}_{k}_{j}';Sm[k0]=w/(abs(w).sum()+1e-12)
    return Sm
def run():
    from features import History
    import pandas as pd
    z=np.load('/tmp/data.npz');ts=z['ts'];lp=z['lp'];rr=np.expm1(np.diff(lp,axis=0));c=z['D'];v=z['M'];hist=History(pd.DataFrame(np.exp(lp)));P=[];W=[];keys=None
    for ii,t in enumerate(ts):
        # skip until enough observations 
        if t<255:continue
        d=dict(v=v[ii],cor=c[ii],eligible=np.isfinite(lp[t]));dic=construct(hist,t,d)
        if keys is None:keys=[k.replace('_'+str(min(504,t))+'_','_full_').replace('_126_','_full_') for k in dic]
        w=np.array(list(dic.values())).T;W.append(w.T);ret=fix(rr[t:t+20]) if t+20<len(lp) else np.zeros((20,100));P.append(ret@w)
    np.savez('/tmp/arb.npz',w=W,p=P,keys=keys,ts=ts[ts>=255])
if __name__=='__main__':run()
