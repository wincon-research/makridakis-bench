import numpy as np,pandas as pd
from scipy.stats import rankdata
import warnings
warnings.filterwarnings('ignore',category=RuntimeWarning)
def rank(x):
    return (rankdata(x,nan_policy='omit')-.5)/max(1,np.isfinite(x).sum())-.5
def std(x):return np.maximum(.00015,np.nanstd(x,axis=0))
def fix(x,v=0):return np.nan_to_num(x,nan=v,posinf=v,neginf=v)
def softclip(x):return np.clip(x,-5,5)
def cats(x):
    r=rankdata(x,axis=-1,nan_policy='omit');n=np.isfinite(x).sum(-1,keepdims=True)
    return np.minimum(4,np.floor((r-.5)*5/np.maximum(n,1)))
def scenario_probs(draw):
    y=cats(draw)
    return np.stack([np.nanmean(np.where(np.isfinite(y),y==k,np.nan),axis=0) for k in range(5)],axis=1)
class History:
    def __init__(self,p):
        self.lp=lp=np.log(p.values); self.r=r=np.vstack([np.full(lp.shape[1],np.nan),np.diff(lp,axis=0)])
        df=pd.DataFrame(r)
        self.sv={h:df.ewm(halflife=h,min_periods=5).std().clip(lower=.00015).values for h in (10,21,42,84,168)}
        self.v=.22*self.sv[10]+.46*self.sv[42]+.32*self.sv[168]
        self.stdret=r/np.roll(self.v,1,axis=0)
        self.stdret[0]=np.nan
    def slice(self,t,h=20,detail=False):
        R=self.r[1:t+1]; n=R.shape[1]; elig=np.isfinite(self.lp[t]); v=self.v[t]; v=np.where(np.isfinite(v),v,np.nanmedian(v))
        s=softclip(self.stdret[1:t+1]); 
        feats=[];names=[];add=lambda name,x:(feats.append(x+np.zeros(n)),names.append(name))
        def addr(name,x): add(name,x);add('rk_'+name,rank(x))
        market=np.nanmean(R,axis=1); marketz=np.nanmean(s,axis=1)
        r0=fix(R); vv=v/np.median(v); addr('lv',np.log(vv))
        for l in (10,21,84,168):add('vs'+str(l),np.log(self.sv[l][t]/v))
        # causal, exponentially weighted factor structure in standardized returns
        e=.5**(np.arange(t-1,-1,-1)/100); Z=fix(s); a=(Z*e[:,None]).T@Z; diag=np.maximum(a.diagonal(),1e-6)**.5; corr=a/diag[:,None]/diag[None,:]; np.fill_diagonal(corr,1)
        coravg=corr.mean(0)/max(.01,corr.mean()**.5)
        add('corm',coravg);addr('beta',coravg*vv)
        eigen,U=np.linalg.eigh(corr)
        inds=np.argsort(corr,axis=1)[:,::-1][:,1:7]; cw=np.take_along_axis(corr,inds,axis=1).clip(.01,1)**6;cw/=cw.sum(1)[:,None]
        add('cmax',np.max(corr-np.eye(n),axis=1)); add('resvar',1-(U[:,-6:]**2*eigen[-6:]).sum(1))
        # projections on historical unsmoothed total returns, evaluated at current vol
        rr=fix(R/v); m1=(rr@U[:,-1:])@U[:,-1:].T; m6=(rr@U[:,-6:])@U[:,-6:].T
        neighbor=np.sum(rr[:,inds]*cw[None,:,:],axis=-1); res=rr-m6
        for L in (1,5,10,21,42,63,126,252,504,1260):
            scale=np.sqrt(min(t,L))
            for nm,arr in [('z',rr),('unm',rr-m1),('res',res),('peer',rr-neighbor)]:
                val=softclip(arr[-L:].sum(0)/scale)
                addr(nm+str(L),val)
            if L in [5,21,63,126,252]:
                add('mkt'+str(L),np.clip(marketz[-L:].sum()/scale,-4.,4.));add('medz'+str(L),np.median(rr[-L:].sum(0)/scale))
        for L in (21,63,252):
            lp=self.lp[max(0,t-L):t+1];add('draw'+str(L),softclip((lp[-1]-np.nanmax(lp,axis=0))/v/np.sqrt(L)))
            add('skew'+str(L),np.nanmean(np.clip(s[-L:],-4,4)**3,axis=0)/(.25+np.nanmean(s[-L:]**2,axis=0))**1.5)
            rel=R[-L:]-market[-L:,None];add('relv'+str(L),np.log(std(rel)/np.nanmedian(std(rel))))
        # returns vs cross-sectional median, tail chances & hist quintile frequencies
        past=self.lp[h:t+1]-self.lp[:t+1-h]; yc=cats(past)
        for L in (126,504,1260):
            ys=yc[-L:]
            for k in range(5):add('freq%d_%d'%(L,k),(np.nansum(ys==k,axis=0)+10)/(np.isfinite(ys).sum(0)+50))
        # factor-adjusted historical scenarios: synthetic 20-day sums scaled to current volatility
        def probs(draw):
            pr=scenario_probs(draw)
            return np.where(np.isfinite(pr),pr,.2)
        # hist aggregated with ex ante vol scaling
        draw=(past/self.v[:t+1-h])*v
        pbase=probs(draw)
        # Gaussian correlated MC with shrunk long/short corr, and empirical 5/20-day standardized resampled blocks
        rng=np.random.default_rng(12791); half=256; g=rng.standard_normal((half,n))@((U*np.sqrt(np.maximum(1e-5,eigen)) ).T);g=np.concatenate([g,-g])
        # approximate predictability of expected log return with weak Sharpe prior
        mu0=(.026*coravg-.35*v+.20*fix(np.nanmean(s,axis=0)).clip(-.09,.09))*np.sqrt(h)
        pgauss=probs((g+mu0)*v)
        for nm,pr in [('hist',pbase),('mc',pgauss)]:
            for k in range(5):add(nm+str(k),pr[:,k])
        feature=np.stack(feats,-1).astype('float32'); feature=np.where(elig[:,None],feature,np.nan)
        data=dict(v=v,cor=corr,mu=mu0,hist=pbase,mc=pgauss,eligible=elig)
        return feature,names,data
