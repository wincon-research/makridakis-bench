import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

def compute_rank_features(P, assets):
    """Replicates build_data.py feature construction, last row only. Returns DataFrame (assets x *_r)."""
    logP=np.log(P); R=logP.diff(); mkt=R.mean(axis=1)
    feats={}
    for h in [3,5,10,21,42,63,126,252]:
        feats[f'mom{h}']=logP-logP.shift(h)
    feats['mom21_5']=feats['mom21']-feats['mom5']
    feats['mom126_21']=feats['mom126']-feats['mom21']
    for h in [10,21,63,126]:
        feats[f'vol{h}']=R.rolling(h).std()
        feats[f'meanrev{h}']=logP-logP.rolling(h).mean()
        feats[f'smom{h}']=feats[f'mom{h}']/(feats[f'vol{h}']*np.sqrt(h)+1e-9)
    for h in [21,63]:
        feats[f'skew{h}']=R.rolling(h).skew()
        feats[f'maxr{h}']=R.rolling(h).max()
        feats[f'minr{h}']=R.rolling(h).min()
        feats[f'downvol{h}']=R.where(R<0).rolling(h).std()
    up=R.clip(lower=0).rolling(14).mean(); dn=(-R.clip(upper=0)).rolling(14).mean()
    feats['rsi14']=100-100/(1+up/(dn+1e-12))
    feats['hi252']=logP-logP.rolling(252).max()
    feats['lo252']=logP-logP.rolling(252).min()
    feats['hi63']=logP-logP.rolling(63).max()
    for h in [63,126,252]:
        cov=R.rolling(h).cov(mkt); var=mkt.rolling(h).var()
        beta=cov.div(var,axis=0)
        feats[f'beta{h}']=beta
        mktcum=mkt.rolling(h).sum()
        feats[f'alpha{h}']=feats[f'mom{h}'].sub(beta.mul(mktcum,axis=0))
    mat=pd.DataFrame({k: feats[k].iloc[-1] for k in feats})
    ranked=mat.rank(pct=True)-0.5
    ranked.columns=[c+'_r' for c in ranked.columns]
    return ranked

class _MLPProb:
    pass

def mlp_probs(P, assets):
    """Seed-ensemble MLP quintile probabilities; None if artifact unavailable."""
    import os
    path=Path(__file__).resolve().parent/'mlp_models.pt'
    if not path.exists():
        return None
    try:
        import torch, torch.nn as nn
        class Net(nn.Module):
            def __init__(self,n):
                super().__init__()
                self.net=nn.Sequential(nn.Linear(n,128),nn.GELU(),nn.Dropout(0.25),nn.Linear(128,64),nn.GELU(),nn.Dropout(0.25),nn.Linear(64,5))
            def forward(self,x): return self.net(x)
        blob=torch.load(path, map_location='cpu', weights_only=False)
        feats=blob['feats']
        ranked=compute_rank_features(P, assets)
        X=ranked.reindex(columns=feats).fillna(0).values.astype(np.float32)
        probs=[]
        for state in blob['states']:
            m=Net(len(feats)); m.load_state_dict(state); m.eval()
            with torch.no_grad():
                probs.append(torch.softmax(m(torch.tensor(X)),dim=1).numpy())
        return np.mean(probs,axis=0)
    except Exception:
        return None

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True); ap.add_argument('--output',required=True)
    a=ap.parse_args(); inp=Path(a.input)
    task=json.load(open(inp/'task.json')); assets=task['assets']; origin=task['origin_id']
    df=pd.read_csv(inp/'prices.csv', parse_dates=['date'])
    P=df.set_index('date')[assets].sort_index()
    logP=np.log(P); R=logP.diff()
    mkt=R.mean(axis=1); ew=logP.mean(axis=1)
    # features at last date
    mom126=(logP.iloc[-1]-logP.iloc[-127])
    mom252=(logP.iloc[-1]-logP.iloc[-253])
    vol63=R.iloc[-63:].std()
    def beta_win(h):
        rr=R.iloc[-h:]; mm=mkt.iloc[-h:]
        return rr.apply(lambda x: np.cov(x.dropna(), mm.loc[x.dropna().index])[0,1]/(mm.var()+1e-12) if x.notna().sum()>20 else np.nan)
    feats=pd.DataFrame({'beta63':beta_win(63),'beta126':beta_win(126),'beta252':beta_win(252),'mom126':mom126,'mom252':mom252,'vol63':vol63})
    feats['beta']=(feats['beta63'].rank(pct=True)+feats['beta126'].rank(pct=True)+feats['beta252'].rank(pct=True))/3.0
    # convert averaged rank (0-1) handled below: rankc(beta) equivalent monotonic
    def rankc(s): return s.rank(pct=True)-0.5
    # market mean-reversion proxy: expected mkt ~ -mom63 of EW index
    mkt_mom63=float(ew.iloc[-1]-ew.iloc[-64])
    exp_mkt=-mkt_mom63
    beta_mult=float(np.clip(1+5*exp_mkt, 0.6, 1.5))
    score=0.25*beta_mult*rankc(feats['beta']).fillna(0) + 1.4*rankc(feats['mom126']).fillna(0) + 0.7*rankc(feats['mom252']).fillna(0)
    pct=rankc(score)  # -0.5..0.5
    # Volatility-aware quintile probabilities: low-vol assets concentrate in middle quintiles,
    # high-vol in extremes (validated: extreme-quintile rate 22% bottom vol quintile vs 62% top).
    # Return_i ~ N(mu_i, sigma_i^2), quintile cuts = normal quintiles scaled by pooled SD.
    from scipy.stats import norm as _norm
    vol21=R.iloc[-21:].std(); vol126=R.iloc[-126:].std()
    vol_avg_rank=(rankc(vol21).fillna(0)+rankc(feats['vol63']).fillna(0)+rankc(vol126).fillna(0))/3.0
    sigma=np.exp(1.0*vol_avg_rank.values)  # vol_avg_rank in -0.5..0.5
    mu=0.075*pct.values*2.0
    S=float(np.sqrt(np.mean(sigma**2)+np.var(mu)))
    cuts=np.array([-np.inf,-0.84162123,-0.2533471,0.2533471,0.84162123,np.inf])*S
    C=_norm.cdf((cuts[None,:]-mu[:,None])/sigma[:,None])
    pr=np.diff(C,axis=1); pr=np.clip(pr,1e-9,None); pr/=pr.sum(axis=1,keepdims=True)
    mp=mlp_probs(P, assets)
    if mp is not None and mp.shape==pr.shape:
        # geometric (log-opinion) pooling: validated equal-or-better than arithmetic in all folds
        pr=np.exp(0.7*np.log(np.clip(pr,1e-9,None))+0.3*np.log(np.clip(mp,1e-9,None))); pr/=pr.sum(axis=1,keepdims=True)
    # class-calibration: pooled probs systematically underweight extreme quintiles
    # (historical pred class means 0.184/0.208/0.213/0.202/0.183 vs 0.20 base rates;
    #  leave-one-fold-out correction improved RPS in every fold)
    pr=pr*np.array([1.088383,0.960784,0.938562,0.990538,1.090766]); pr/=pr.sum(axis=1,keepdims=True)
    # portfolio: inverse-vol (by vol rank) long-all, tilted by score rank, L1=1
    vol_rank=rankc(feats['vol63']).fillna(0).values+0.5  # 0..1
    base=1.0/(0.3+vol_rank); 
    w_long=base*(1.0+pct.values)  # pct -0.5..0.5 => factor 0.5..1.5
    w_long=np.clip(w_long,0,None); w=w_long/w_long.sum()
    # 15% shrinkage blend toward shrinkage minimum-variance portfolio (validated IR improvement:
    # pooled IRper20 1.20->1.28, folds 0.79->0.94 / 2.88->3.18 / 0.29->0.23 vs unblended)
    try:
        X=R.iloc[-252:].fillna(0).values
        C=np.cov(X,rowvar=False); C=0.7*C+0.3*np.diag(np.diag(C))
        inv=np.linalg.pinv(C+1e-8*np.eye(len(assets)))
        w_mv=inv@np.ones(len(assets)); w_mv=np.clip(w_mv,0,None)
        if w_mv.sum()>0:
            w_mv=w_mv/w_mv.sum(); w=0.85*w+0.15*w_mv; w=w/w.sum()
    except Exception:
        pass
    out=pd.DataFrame({'origin_id':origin,'series_id':assets,'p1':pr[:,0],'p2':pr[:,1],'p3':pr[:,2],'p4':pr[:,3],'p5':pr[:,4],'weight':w})
    out.to_csv(a.output,index=False)
if __name__=='__main__': main()
