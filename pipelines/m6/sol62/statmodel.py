import numpy as np
from scipy.stats import norm, qmc, rankdata
from validate import *

def diag(d,ix):
    x=d['x'][ix]; u=d['u'][ix]; y=d['y'][ix]
    s=ndtri(u)
    scores=[]
    for j,n in enumerate(d['names']):
        z=x[...,j]
        zit=(z-np.nanmean(z,axis=1,keepdims=True))/(np.nanstd(z,axis=1,keepdims=True)+1e-9)
        v=np.nanmean(zit*s,axis=1)
        vs=np.nanmean(zit*(s**2-1),axis=1)
        vals=[]
        for a in (v,vs):
            vals.extend(np.mean(a[(ix>=c)&(ix<e)]) for c,e in zip(STARTS,(*STARTS[1:],99999)))
        scores.append((str(n),v.mean(),vs.mean(),vals))
    for name,k in [('mean',1),('vol',2)]:
        print(name)
        for n,m,v,vs in sorted(scores,key=lambda x:-abs(x[k]))[:32]:
            print(f'{n:18} {m:+.3f} {v:+.3f}',np.round(vs,3))
def empirical(d, ix, v, lookback=480, half=200, tilt=0.0, sym=.50, horizon=H):
    y=d['y']
    n=y.shape[-1]
    ans=[]
    for t,s in zip(ix,v):
        inds=np.arange(max(65,t-lookback),t-horizon+1)
        a=y[inds]
        z=a-np.nanmean(a,axis=1,keepdims=True)
        rweight=2.**((inds-inds[-1])/half)
        ok=np.isfinite(z)
        mu=(rweight@np.where(ok,z,0))/(rweight@ok+1e-9)
        z=z-mu
        sd=np.sqrt((rweight@np.where(ok,z*z,0))/(rweight@ok+1e-9))
        sd=np.where(sd>.005,sd,np.nanmedian(sd))
        z=z/np.maximum(sd,1e-6)
        # Historical dependence stays intact; missing observations imputed using independent normal scores.
        if not ok.all():
            z=np.where(ok,z,np.random.default_rng(2026).standard_normal(z.shape))
        proj=z*s
        mw=tilt*mu/np.maximum(sd,1e-6)*s
        def freq(x):
            ri=rankdata(x,axis=1,method='ordinal')
            cls=(ri-1)*5//n
            return np.stack([(rweight@(cls==j))/rweight.sum() for j in range(5)],axis=-1)
        ans.append(sym*freq(-proj+mw)+(1-sym)*freq(proj+mw))
    return np.stack(ans)
def gsim(d,ix,v,wb=252, df=6, mu=None, draws=512):
    n=v.shape[-1]
    U=qmc.Sobol(n,scramble=True,seed=726).random_base2(int(np.log2(draws)))
    z=ndtri(U)
    r=np.diff(d['logp'],axis=0)
    out=[]
    for i,t in enumerate(ix):
        a=r[max(0,t-wb):t].clip(-.25,.25)
        a=a-np.nanmean(a,axis=1,keepdims=True)
        a=np.nan_to_num(a-np.nanmean(a,axis=0,keepdims=True))
        a=a/np.sqrt((a*a).sum(0)+1e-8)
        cov=.84*(a.T@a)+.16*np.eye(n)
        q=(z @ np.linalg.cholesky(cov).T)*v[i]
        if mu is not None:q+=mu[i]
        cl=(rankdata(q,axis=1,method='ordinal')-1)*5//n
        out.append(np.stack([(cl==k).mean(0) for k in range(5)],axis=-1))
    return np.stack(out)
def rankfit(d,tr,va,reg=.15,feature_set='simple',tail=99999, half=99999):
    fs='mom5_q rmom10_q rmom20_q rmom60_q rmom120_q rmom252_q sr20_q sr120_q beta120_q b_orth_sd60_q ev35_q draw252_q skew60_q con_q p20_q p60_q p120_q rel20_q rel60_q vr_q life_q'.split()
    if feature_set=='mean': fs='mom5_q rmom20_q rmom60_q rmom120_q rmom252_q beta120_q ev35_q con_q p20_q p60_q p120_q'.split()
    if feature_set=='peer': fs='p5_q p20_q p60_q p120_q con_q rel20_q rel60_q beta120_q ev35_q'.split()
    ix=np.r_[tr[-tail:],va]
    x=np.nan_to_num(columns(d,fs,ix))
    if feature_set=='interact':
        p=np.nan_to_num(columns(d,['market20','market120','mvr'],ix))
        inter=np.stack([(p[...,0]*12).clip(-2,2), (p[...,1]*7).clip(-2,2), (p[...,2]-1).clip(-2,2)],axis=-1)
        x=np.concatenate([x,*[x*inter[...,i,None] for i in range(inter.shape[-1])]],axis=-1)
    x=x-x.mean(1,keepdims=True)
    tr=tr[-tail:]
    kt=len(tr)
    a=x[:kt].reshape(-1,x.shape[-1])
    yy=ndtri(d['u'][tr]).ravel()
    ok=np.isfinite(yy)
    w=np.repeat(2.**((tr-tr[-1])/half),x.shape[1])[ok]
    a=a[ok]; yy=yy[ok]; aw=a*w[:,None]
    b=np.linalg.solve(a.T@aw/w.sum()+reg*np.eye(x.shape[-1]),(aw.T@yy)/w.sum())
    return x[kt:]@b,b

if __name__=='__main__':
    import argparse
    api=argparse.ArgumentParser();api.add_argument('--mode',default='vol');a=api.parse_args()
    d=dict(np.load('/tmp/panel0.npz'))
    ix=np.concatenate([va for tr,va in datesplits(len(d['x']))])
    if a.mode=='diag':
        diag(d,ix)
        quit()
    if a.mode=='sim':
        v=vol(d,ix,'blend')
        out={}
        for wb in (120,252,500):
            p=gsim(d,ix,v,wb)
            report_prob(d,ix,p,f'Gaussian-sim {wb}')
            out[f'gsim{wb}']=p
        for look,half in ((252,90),(500,200),(1100,450)):
            for sym in (.5,.2):
                p=empirical(d,ix,v,look,half,sym=sym)
                report_prob(d,ix,p,f'Empirical {look} {half} {sym}')
                out[f'emp{look}_{sym}']=p
        np.savez('/tmp/sim.npz',ix=ix,**out)
        quit()
    n=len(d['x'])
    v=vol(d,ix,'blend')
    report_prob(d,ix,np.full_like(d['c'][ix,...,None],.2,dtype=float)*np.ones(5),'Unif')
    out={}
    # Exact submitted baseline.
    rv=np.stack([np.nanstd(np.diff(d['logp'],axis=0)[t-79:t]-np.nanmean(np.diff(d['logp'],axis=0)[t-79:t],axis=-1,keepdims=True),axis=0,ddof=1) for t in ix])
    rv=fill_cs(rv)
    rv=np.sqrt(.85*rv**2+.15*np.median(rv,1,keepdims=True)**2)
    out['base']=base_probability(np.zeros_like(rv),rv)
    report_prob(d,ix,out['base'],'Submitted baseline')
    for h in ['base','blend','slow','fast','raw','diffbeta','rsd20','rsd60','rsd120','rsd252','erv90','b_orth_sd60','ev35','down60']:
        ss=vol(d,ix,h)
        for power in (.65,1.,1.30):
            pp=base_probability(np.zeros_like(ss),ss**power)
            report_prob(d,ix,pp,f'{h} power {power}')
            out[f'{h}_{power}']=pp
    for df in (3,5,8):
        for power in (.7,1,1.3):
            p=base_probability(np.zeros_like(v),v**power,df)
            report_prob(d,ix,p,f't{df} power {power}')
            out[f't{df}_{power}']=p
    for fs in ('mean','peer','simple','interact'):
        for reg in (.05,.25,1):
            for hl in (250,99999):
                z=np.concatenate([rankfit(d,tr,va,reg,fs,half=hl)[0] for tr,va in datesplits(n)])
                for mag in (.35,.75,1.1):
                    mu=z*3.6*np.median(v,axis=1,keepdims=True)*mag
                    pp=base_probability(mu,v)
                    k=f'{fs}_{reg}_{hl}_{mag}'
                    out[k]=pp
                    report_prob(d,ix,pp,k)
    np.savez_compressed('/tmp/stat0.npz',ix=ix,**out)
