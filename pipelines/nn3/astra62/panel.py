import numpy as np
from scipy.linalg import cho_factor,cho_solve
from functools import lru_cache
from scipy.special import softmax
from scipy.ndimage import uniform_filter1d
from calresearch import calmat
from gplib import gp
from threadpoolctl import threadpool_limits

@lru_cache(maxsize=30)
def calcals(n):
    return np.array([calmat(i,n) for i in range(4*12)])
def findcal(Z,h,m,trace=False):
    # Whiten the panel with a diffuse seasonal / local trend nuisance prior.
    n,d=Z.shape
    if m!=12 or n<15: return np.zeros((n+h,0)),0.
    t=np.arange(n);D=abs(t[:,None]-t);M=(D%m==0)*1.
    C=calcals(n+h).copy(); C-=C[:,:n].mean(1,keepdims=True)
    # remove average within-month trading day pattern; flexible seasonal term separately estimated
    for j in range(m):
        C[:,j::m]-=C[:,j:n:m].mean(1,keepdims=True)
    V=np.eye(n)+np.minimum.outer(t,t)*.07+np.exp(-D/3)*.4+M*2+2+np.outer(t/n,t/n)*3.
    Vi=cho_solve(cho_factor(V),np.eye(n)); Z=Z-Z.mean(0)
    Z=Z/(np.mean(Z*(Vi@Z),axis=0)+1e-12)**.5
    # Prior marginal likelihood over calendars, with a range of effects
    C0=C[:,:n,:];B=C0.transpose(0,2,1)@Vi; G=B@C0; g=B@Z
    like=[]; results=[]
    for variance in [.2,1.5,6]:
        A=G+np.eye(7)/variance
        ll=(np.sum(g*np.linalg.solve(A,g),axis=1)/n).clip(0,.98)
        like.append(-.5*n*np.log1p(-ll)-.5*np.linalg.slogdet(A*variance)[1][:,None])
    like=np.stack(like,axis=-1)
    from scipy.special import logsumexp
    ev=np.logaddexp(0,logsumexp(like,axis=-1)-np.log(3))-np.log(2)
    # Combine broad evidence but avoid overconfidence from correlated series
    l=ev.mean(1)*min(5,d**.65); probs=softmax(l)
    if trace: print('calendar',n,d,np.round(np.sort(probs)[-5:],2),np.argmax(probs),np.round(ev[np.argmax(probs)],1))
    order=np.argsort(-probs)[:6]
    CC=np.concatenate([C[i]*p**.5 for i,p in zip(order,probs[order])],axis=-1)
    return CC,np.max(l)/min(d,5)
def detrend(z):
    n=len(z); t=np.arange(n)
    lm=uniform_filter1d(z,size=min(13,n),axis=0,mode='reflect')
    return z-lm
def pooledK(Z,h,m,cal=None):
    # Extract annual harmonic and irregular month covariances shared within the panel.
    n,d=Z.shape; u=np.arange(n+h);t=u[:n]
    R=detrend(Z)
    if cal is not None and cal.shape[1]:
        C=cal[:n]; beta=np.linalg.solve(C.T@C+2*np.eye(C.shape[1]),C.T@R); R-=C@beta
    prof=np.array([R[t%m==j].mean(0) if np.any(t%m==j) else np.zeros(d) for j in range(m)]); prof-=prof.mean(0)
    norm=(np.std(R-prof[t%m],axis=0)+.4*np.std(prof,axis=0)+1e-7)
    PP=prof/norm
    # covariance across normalized seasonal profiles. Average over many series.
    U,S,_=np.linalg.svd(PP,full_matrices=False)
    S=S**2/d
    S=(S-np.median(S)).clip(0);S[5:]=0.
    if S.sum()<1e-8: return None
    K=(U*S)@U.T;K/=np.trace(K)/m
    return np.array([K[(u%m)[:,None],u%m]]),[.9]
def panelGP(ys,h=18,m=12,power=.5,mode='cp',alpha=1.,trace=False):
    lens=np.array(list(map(len,ys)));pr=[None]*len(ys)
    for n in np.unique(lens):
        ids=np.where(lens==n)[0];Y=np.stack([ys[i] for i in ids],axis=1)
        Z=Y/np.maximum(1e-7,np.mean(abs(Y),axis=0))
        Z-=np.minimum(np.min(Z,axis=0),0.)
        Z=np.log(Z.clip(1e-4)) if power==0 else Z.clip(1e-4)**power
        CC=None
        if 'c' in mode and len(ids)>=1 and n>=2*m-3:
            CC,_=findcal(Z,h,m,trace); CC=CC if CC.shape[1] else None
        pk=pooledK(Z,h,m,CC) if 'p' in mode and len(ids)>=4 else None
        for i in ids:
            pr[i]=gp(ys[i],h,m,power,alpha=alpha,student=2.5 if 'r' in mode else 0,cal=CC,pool=pk)
    return np.array(pr)
