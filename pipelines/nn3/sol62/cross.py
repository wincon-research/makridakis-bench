from functools import lru_cache
from collections import defaultdict
import numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
from statfast import safe_ac

@lru_cache(maxsize=128)
def designs(n,h,m):
    t=np.arange(n+h)
    ph=(t-n)%m
    X=(ph[:,None]==np.arange(m)).astype(float)-1/m
    H=np.column_stack([np.ones(n), (t[:n]-n+1)/m])
    return X,H,ph

def smoothmat(n,scale=4):
    # one-sided time endpoint weighted local linear smoother
    t=np.arange(n)
    d=t[None,:]-t[:,None]
    w=np.exp(-.5*(d/scale)**2)
    W=w/w.sum(1,keepdims=True)
    mu=(W*d).sum(1,keepdims=True)
    s=(W*(d-mu)**2).sum(1,keepdims=True)
    return W

def correlation(a):
    a=a-a.mean(axis=1,keepdims=True)
    a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-9)
    return a@a.T

def consensus(Z,X,m,reg,ptype,shrink):
    # Z: one row per related series; common phase alignment
    n=Z.shape[1]
    Z0=Z-Z@reg.T
    effect=Z0@X/np.maximum(np.square(X).sum(0),1)
    sig=np.maximum(np.std(Z0,axis=1),.004)
    phase=(np.arange(n)-n)%m
    k=n//m
    sres=Z0-effect[:,phase]
    if k>=2:
        Z2=Z0[:,-k*m:].reshape(len(Z),k,m).copy()
        Z2-=Z2.mean(-1,keepdims=True)
        days=Z2.mean(1)
        cov0=((days-days.mean(0)).T@(days-days.mean(0)))/len(Z)
        cc=Z2-days[:,None]
        vn=np.mean(cc**2,axis=(1,2))*k/(k-1)
        noise=np.sqrt(vn)
        a=np.exp(-np.arange(k)[::-1]/5)
        daysn=days/np.maximum(sig[:,None],1e-6)
    else:
        noise=sig
        daysn=effect/sig[:,None]
    if ptype==0: return 0*effect,np.eye(m),noise
    sim=correlation(daysn)
    np.fill_diagonal(sim,0)
    max_k=max(4,int(len(Z)*.12))
    ix=np.argsort(sim,axis=1)[:,-max_k:]
    onehot=np.zeros(sim.shape); onehot[np.arange(len(Z))[:,None],ix]=1
    w=np.maximum(sim,0)**3*onehot
    w/=np.maximum(w.sum(1,keepdims=True),1e-6)
    mmu=np.median(daysn,axis=0)
    if ptype==1: pp=np.broadcast_to(mmu,effect.shape)
    elif ptype==2: pp=.70*mmu+.3*w@daysn
    elif ptype==3: pp=.40*mmu+.6*w@daysn
    else:
        # Broad hierarchical covariance prior for seasonal shape.
        pp=.7*mmu+.3*w@daysn
    pp=pp-pp.mean(1,keepdims=True)
    dev=daysn-daysn.mean(0)
    cov=(dev.T@dev)/max(len(dev),1)
    K=np.eye(m)*.65+cov*2
    return pp*sig[:,None]*shrink,K,noise

def pair_epoch(Z,R,T,ptype,m,posterior=True):
    # Use cross-sectional signal to reduce noise when estimating local levels.
    if ptype==0 or len(Z)<4: return np.zeros_like(R), np.zeros_like(R)
    obs_scale=np.maximum(np.std(R-T,axis=1),.003)
    rstd=np.maximum(np.std(R,axis=1),obs_scale)
    A=R/rstd[:,None]
    if ptype>=4:
        C=correlation(np.diff(A,axis=1))*.7+.3*correlation(A)
    elif ptype==3:
        C=correlation(A)
    else:
        C=correlation(T)
    np.fill_diagonal(C,-1)
    B=np.maximum(C,0)
    power=6 if ptype in [1,3,4] else 3
    w=B**power
    w/=np.maximum(w.sum(1,keepdims=True),1e-8)
    feat=w@A
    b0=np.sum(feat*feat,axis=1,keepdims=True)
    beta=np.sum(A*feat,axis=1,keepdims=True)/np.maximum(b0+.3,1e-9)
    beta=np.clip(beta,0,3)
    clean=feat*beta*rstd[:,None]
    kn=np.sum(w,axis=1)>0
    return clean*kn[:,None], C

def cross_groups(hist,groups,ms,hs,params):
    rs=[None]*len(hist)
    sub=defaultdict(list)
    for i,(x,g,m,h) in enumerate(zip(hist,groups,ms,hs)):
        if np.any(x<=0) or len(x)<16:
            rs[i]=np.repeat(np.median(x[-m:]),h)
        else:sub[g,m,h].append(i)
    for (g,m,h),ix in sub.items():
        lens=np.array([len(hist[i]) for i in ix])
        # Shared length determined robustly; all candidate histories are end-aligned.
        # Use earlier parts of long series for standalone seasonality in a separate model.
        n=int(np.quantile(lens,.14,method='lower'))
        good=[i for i in ix if len(hist[i])>=n]
        hp=dict(params)
        if hp.get('split',1) and g==1:
            hp['ptype']=0
            hp['pool']=params.get('pool_l',max(params.get('pool',0)-.2,0))
        pp=fit_group(np.stack([hist[i][-n:] for i in good]),h,m,hp,g)
        for i,p in zip(good,pp): rs[i]=p
        for i in ix:
            if rs[i] is None:
                rs[i]=fit_group(np.asarray(hist[i])[None,:],h,m,{**hp,'pool':0,'ptype':0},g)[0]
    return rs

def fit_group(Y,h,m,pr,g):
    tr=pr.get('tr',.35)
    pw=pr.get('pow',3.5); ptype=pr.get('ptype',2); pool=pr.get('pool',.4)
    sh=pr.get('shrink',.65); lam=pr.get('lambda',1.); lk=pr.get('lev',.6)
    K,n=Y.shape
    sc=np.median(Y,axis=1); r=Y/sc[:,None]
    Z=np.log(r) if tr==0 else np.expm1(tr*np.log(r))/tr
    X,T,phase=designs(n,h,m); ds=X[:n]
    S=smoothmat(n,pr.get('smooth',4.5)); Lin=T@np.linalg.pinv(T)
    if K<=4: ptype=0;pool=0
    pp,pc,n0=consensus(Z,ds,m,Lin,ptype,sh)
    inv=np.linalg.inv(pc)
    ws=.5**((n-1-np.arange(n))/pr.get('half',60)); ws=ws/ws.mean()
    def fit(Z,pp,P,w):
        x0=ds[None,:,:]*w[:,:,None]
        A=np.einsum('bnm,nj->bmj',x0,ds)+P
        a=np.einsum('bnm,bn->bm',x0,Z)+np.einsum('bmj,bj->bm',P,pp)
        return np.linalg.solve(A,a[:,:,None])[:,:,0]
    w=np.repeat(ws[None,:],K,0)
    c0=(Z-Z@Lin.T)
    aa=c0@ds/np.maximum(np.square(ds).sum(0),1)
    resid=c0-aa@ds.T
    s2=np.sum(resid**2,axis=1)/max(n-m-2,4)
    s1=np.mean(aa**2,axis=1)-(m-1)/n*s2
    r1=np.clip(s1/np.maximum(s2,1e-9),0,60)
    pp=pp*(1-.5*r1/(1+r1))[:,None]
    if pr.get('noise',0)==1:
        # Smooth cross-phase noise estimation, allowing heterogeneous variances.
        robs=(resid**2)@np.abs(ds); robs/=np.abs(ds).sum(0)
        robs=robs[:,phase[:n]]
        w=w/np.clip(.65+.35*robs/np.maximum(s2[:,None],1e-6),.4,4)
    pscale=lam/np.maximum(r1,.05)
    Penal=pscale[:,None,None]*inv[None]
    a=fit(c0,pp,Penal,w)
    for it in range(2):
        de=Z-a@ds.T
        L=de@S.T
        fitw=w
        if pr.get('rob',2.5):
            resid=Z-a@ds.T-L
            sig=np.maximum(np.median(np.abs(resid-np.median(resid,axis=1,keepdims=True)),axis=1)*1.4826,.55*np.sqrt(s2))
            sg=np.maximum(sig,1e-6)
            fitw=w/np.maximum(1,np.abs(resid)/(sg[:,None]*pr.get('rob',2.5)))
            L=((de*fitw)@S.T)/np.maximum(fitw@S.T,1e-9)
        a=fit(Z-L,pp,Penal,fitw)
    ss=Z-a@ds.T
    T2=ss@S.T
    clean,C=pair_epoch(Z,ss,T2,pr.get('pair',1) if pool>0 else 0,m)
    xx=ss-pool*clean
    # Infer persistence from strength of smooth trajectory relative to irregular part.
    yy=pool*clean
    fm=np.arange(1,h+1)
    def flevel(A,smooth,weight):
        k=min(n,3*m); U=A[:,-k:]
        R=U-U.mean(1,keepdims=True)
        c1=np.sum(R[:,1:]*R[:,:-1],axis=1)/np.maximum(np.sum(R**2,axis=1),1e-9)
        c2=np.sum(R[:,2:]*R[:,:-2],axis=1)/np.maximum(np.sum(R**2,axis=1),1e-9)
        c=np.clip(.35*c1+.65*c2,0,.87)
        F=smooth@S.T
        med=np.median(A,axis=1)
        recentlw=min(m,n)
        # Adapt between long-run mean and a low-pass level, with a prior against extrapolation.
        level=(.48+.50*c)*np.mean(A[:,-recentlw:],axis=1)+(.52-.50*c)*med
        dlocal=(F[:,-1]-level)
        momentum=(F[:,-1]-F[:,max(0,n-1-int(.65*m))])
        alpha=np.clip(.12+.9*c,0,1)*lk
        shift=alpha[:,None]*(dlocal[:,None])*np.exp(-fm[None]/(m*(.55+4*c[:,None])))
        drift=np.clip((c-.2)/.6,0,1)*pr.get('trend',.30)*momentum
        floor=(A[:,-1]-F[:,-1])*np.clip(c1-.4,0,.40)
        ret=level[:,None]+shift+drift[:,None]*(1-np.exp(-fm/m))+floor[:,None]*(.54**fm)
        return ret
    seasonal=a@X[n:].T
    p=flevel(xx,xx,1)+flevel(yy,yy,1)+seasonal
    if tr==0: p=np.exp(np.clip(p,-12,12))
    else:p=np.maximum(1+tr*p,1e-5)**(1/tr)
    return np.clip(p,np.min(r,axis=1,keepdims=True)*.35,np.max(r,axis=1,keepdims=True)*2.8)*sc[:,None]
