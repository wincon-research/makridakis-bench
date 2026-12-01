import numpy as np
from validate import *
from scipy.linalg import solve
from scipy.special import expit

def covmatrix(logp,t,lookback=350,halflife=75,diag=.33):
    r=np.diff(logp[max(0,t-lookback):t+1],axis=0).clip(-.20,.20)
    wt=2.**((np.arange(len(r))-(len(r)-1))/halflife); wt/=wt.sum()
    mask=np.isfinite(r)
    rr=np.nan_to_num(r)
    mu=(wt@rr)/(wt@mask+1e-10)
    r=np.where(mask,r-mu,0)
    v=(r.T*wt)@r
    sz=np.diag(v)
    msz=np.median(sz[sz>1e-8])
    sz=np.maximum(sz,msz*.28)
    v=v*(1-diag)+diag*np.diag(sz)+.02*msz*np.eye(len(v))
    return v,mu,rr

def proj(x,mass=1.):
    u=np.sort(x)[::-1]; q=(np.cumsum(u)-mass)/np.arange(1,len(u)+1)
    return np.maximum(x-q[np.flatnonzero(u>q)[-1]],0)

def gmv(v, prior=None, short=0., niter=35):
    a=np.ones(len(v))
    u=solve(v,a if prior is None else prior,assume_a='pos')
    if short is None:
        return u/np.abs(u).sum()
    if short>0:
        if u.sum()>0 and -u.clip(max=0).sum()<short*u.sum(): return u/u.sum()
        u=u/max(np.abs(u).sum(),1e-8)
        if u.max()>0 and u.min()<0:
            u=proj(u,1+short)-proj(-u,short)
            return u
    l=np.max(v.sum(1))
    if prior is None: y=u=proj(u/max(u.sum(),1e-7))
    else: y=u=proj(u/max(abs(u).sum(),1e-7))
    pr=np.zeros_like(u) if prior is None else prior
    for i in range(niter):
        z=proj(y-(v@y-pr)/l)
        y=z+((i+1)/(i+4))*(z-u)
        u=z
    return u

def alpha_port(v,a,mode='raw',beta=None):
    a=a-a.mean()
    if mode=='raw':
        w=a/np.diag(v)**.5;w-=w.mean()
    else:
        cc=np.stack([np.ones(len(v)),beta] if mode=='neutral' else [np.ones(len(v))],axis=1)
        b=solve(v,np.column_stack([a,cc]),assume_a='pos')
        w=b[:,0]-b[:,1:]@np.linalg.solve(cc.T@b[:,1:],cc.T@b[:,0])
    return w/(np.abs(w).sum()+1e-9)

def covariance_paths(d,ix,hl=80,diag=.38,look=350):
    va=[];mv=[];lv=[];iv=[];lvsh=[];mn=[]
    for t in ix:
        v,mu,r=covmatrix(d['logp'],t,look,hl,diag)
        va.append(v)
        mv.append(gmv(v))
        lv.append(gmv(v,short=.7))
        iv.append(gmv(v,short=None))
        lvsh.append(gmv(v,short=.20))
        mn.append(mu)
    return np.stack(va),np.stack(mn),np.stack(mv),np.stack(lv),np.stack(iv),np.stack(lvsh)

def apply_vol(w,v,target=.008):
    gross=np.abs(w).sum(-1)
    w=w/gross[:,None]
    sig=np.sqrt(np.einsum('ti,tij,tj->t',w,v,w))
    return w*np.clip(target/(sig+1e-7),.25,1)[:,None]
def normalize(w):return w/(np.abs(w).sum(-1,keepdims=True)+1e-10)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--mode',default='simple');a=ap.parse_args()
    d=dict(np.load('/tmp/panel0.npz')); T,A=d['logp'].shape
    ix=np.concatenate([va for tr,va in datesplits(T)])
    get=lambda *n:np.nan_to_num(columns(d,list(n),ix),nan=0).squeeze(-1) if len(n)==1 else np.nan_to_num(columns(d,list(n),ix),nan=0)
    bet=get('beta120')
    raw=np.stack([np.nanstd(np.diff(d['logp'],axis=0)[t-79:t],axis=0,ddof=1) for t in ix])
    raw=fill_cs(raw)
    w0=normalize(1/np.maximum(raw,.004)**1.5)
    eq=np.ones_like(w0)/A
    eval_port(d,ix,eq,'Equal')
    eval_port(d,ix,w0,'Submitted baseline')
    for k in (.6,1.5,2.5,4):
        for col in ('ev35','sd252','beta120','b_orth_sd120'):
            w=normalize(1/np.maximum(get(col),.28 if col=='beta120' else .005)**k)
            eval_port(d,ix,w,f'inv {col} {k}')
    Va,M,MV,LV,IV,LS=covariance_paths(d,ix)
    W=np.stack((eq,w0,MV,LV,IV,LS),axis=0)
    for n,w in zip(('eq','w0','gmv','gmv sh7','gmv short','gmv sh2'),W):
        w=normalize(w)
        eval_port(d,ix,w,n)
        for target in (.0045,.007,.009):
            eval_port(d,ix,apply_vol(w,Va,target),f'{n} vol{target}')
    for diag,hl in ((.20,35),(.65,90),(.43,160),(.7,160)):
        Vs,m,wu,ws,wl,ls=covariance_paths(d,ix,hl,diag,550)
        eval_port(d,ix,normalize(wu),f'gmv {diag} {hl}')
        eval_port(d,ix,normalize(ls),f'gmv sh2 {diag} {hl}')
        eval_port(d,ix,normalize(wl),f'gmv short {diag} {hl}')
    np.savez('/tmp/port0.npz',ix=ix,Va=Va,M=M,MV=MV,LV=LV,IV=IV,LS=LS,w0=w0,eq=eq)
    for market_col in ('market5','market10','market20','market40','market60','market120','ddm','macc','mbr','mvr'):
        mm=get(market_col).mean(-1)
        scale=np.std(mm[:200]); med=np.mean(mm[:200])
        signal=np.tanh((mm-med)/(scale+1.e-10))
        for di in (1,-1):
            for wg in (eq,MV):
                w=apply_vol(wg,Va,.007)
                s=np.abs(w).sum(-1)
                w=normalize(w)*np.clip(s*(1+di*.5*signal),.25,1)[:,None]
                eval_port(d,ix,w,f'timing {market_col} {di} {"eq" if wg is eq else "mv"}')
    signals={}
    specs=['mom5_q','rmom10_q','rmom20_q','rmom60_q','rmom120_q','rmom252_q','sr20_q','sr120_q','beta120_q','b_orth_sd60_q','ev35_q','draw252_q','skew60_q','con_q','p20_q','p60_q','p120_q','rel20_q','rel60_q','vr_q','life_q']
    for name in specs: signals[name]=get(name)
    signals['hist_mean']=M
    # Exclude most recent 20d on slower cross-sectional trend.
    signals['mom_60_20']=get('mom60')-get('mom20')
    signals['mom_252_20']=get('mom252')-get('mom20')
    for nm,sg in signals.items():
        for mode in ('raw','inv','neutral'):
            wa=np.stack([alpha_port(v,ai,mode,b) for v,ai,b in zip(Va,sg,bet)])
            ne=eval_port(d,ix,wa,f'alpha {nm} {mode}')
            eval_port(d,ix,normalize(.54*MV+.46*wa),f'mix {nm} {mode}')
            if ne<0:eval_port(d,ix,normalize(.54*MV-.46*wa),f'minus {nm} {mode}')


def allocation_neutral(c,score,base,beta,mode='both'):
    factor=c@base
    factor=factor/(np.std(factor)+1e-9)
    v=np.ones(len(score))
    if mode=='both':
        C=np.column_stack([v,beta,factor])
    elif mode=='portfolio':
        C=np.column_stack([v,factor])
    elif mode=='market_cov':
        factor=c.mean(1)
        C=np.column_stack([v,factor/(np.std(factor)+1e-9)])
    elif mode=='soft':
        b=(beta-np.mean(beta))/(np.std(beta)+1e-9)
        C=np.column_stack([v,.65*b+.35*(factor-factor.mean())])
    else:raise ValueError(mode)
    a=score-score.mean()
    x=solve(c,np.column_stack([a,C]),assume_a='pos')
    shp=x[:,0]-x[:,1:]@np.linalg.pinv(C.T@x[:,1:])@(C.T@x[:,0])
    return shp/(np.abs(shp).sum()+1e-12)
