import numpy as np
from scipy.linalg import cho_solve,cho_factor
from scipy.optimize import minimize
from functools import lru_cache

@lru_cache(maxsize=80)
def kernels(n,h,m):
    t=np.arange(n+h,dtype=float);t1=t[:,None];t2=t[None,:];d=abs(t1-t2);tau=7
    v=lambda x: x+tau*np.expm1(-x/tau)
    K=[np.minimum(t1,t2),.5*(v(t1)+v(t2)-v(d)),np.exp(-d/2.5), np.equal(d % m,0),np.cos(d*(2*np.pi/m)),np.cos(d*(4*np.pi/m)),np.equal(d%m,0)*np.exp(-d/28), (t1/(n*.5))*(t2/(n*.5))]
    return np.array(K)
def gp(y,h=18,m=12,power=0.,retpar=False,prior=None,alpha=1.,student=0,cal=None,pool=None):
    y=np.array(y,dtype=float);n=len(y)
    scale=max(np.mean(abs(y)),1e-6)
    floor=y.min()/scale if y.min()<0 else 0.
    z=(y/scale-floor).clip(.0001)
    z=np.log(z) if power==0 else (z**power-1)/power
    K=kernels(n,h,m)
    if prior is None: prior=np.array([.07,.04,.1,.6,.4,.15,.1,.45])
    # all variance parameters relative to obs noise
    if cal is not None:
        K=np.concatenate([K,np.array([cal@cal.T])])
        prior=np.r_[prior,0.16]
    if pool is not None:
        pk,pr=pool
        K=np.concatenate([K,pk])
        prior=np.r_[prior,pr]
    prior=np.log(prior)
    lam=alpha*np.r_[np.array([.19,.19,.21,.17,.17,.2,.21,.22]),np.full(len(prior)-8,.22)]
    train=np.ascontiguousarray(K[:,:n,:n].reshape(len(K),-1))
    I=np.eye(n);one=np.ones(n); const=np.std(z)
    if const<1e-6: return np.full(h,y[-1])
    z=z/const; z0=z.mean(); z-=z0
    def calc(logpar,noise,final=False):
        var=np.exp(logpar)
        A=(var@train).reshape(n,n)+I*noise
        try: L=cho_factor(A,lower=True,check_finite=False)
        except: return (1e10,np.zeros_like(logpar))
        Az,Au=cho_solve(L,np.stack([z,one],axis=1),check_finite=False).T
        b=Az.sum()/Au.sum()
        Az=Az-b*Au
        s2=max(1e-12,z@Az/(n-1))
        if final: return b,Az,var,s2,cho_solve(L,I,check_finite=False).diagonal()
        cost=.5*((n-1)*np.log(s2)+2*np.log(L[0].diagonal()).sum()+np.log(Au.sum())+np.sum(lam*(logpar-prior)**2))
        G=cho_solve(L,I,check_finite=False)-np.outer(Au,Au)/Au.sum()-np.outer(Az,Az)/s2
        jac=.5*var*(train@G.ravel())+lam*(logpar-prior)
        return cost,jac
    logpar=prior.copy();noise=np.ones(n)
    for itr in range(2 if student else 1):
        opt=minimize(calc,logpar,args=(noise,),jac=True,method='L-BFGS-B',bounds=[(-12,10)]*len(prior),options={'maxiter':40,'ftol':1e-7})
        logpar=opt.x;b,Az,var,s2,dd=calc(logpar,noise,True)
        if itr==0 and student:
            # conditional LOO residual overdispersion, mild robust correction
            e=Az/np.maximum(dd,1e-8)**.5/s2**.5
            noise=(1+(abs(e)/student)**2).clip(1,20)
    kr=(var@np.ascontiguousarray(K[:,n:,:n].reshape(len(K),-1))).reshape(h,n)
    p=(b+kr@Az+z0)*const
    p=(np.exp(np.clip(p,-11,5)) if power==0 else (1+power*p).clip(.00001)**(1/power))
    pr=(p+floor)*scale
    if retpar: return pr,np.exp(logpar)
    return pr.clip(min(y)*.65 if min(y)>=0 else -1e20,max(y)*1.6 if max(y)>0 else 1e20)
