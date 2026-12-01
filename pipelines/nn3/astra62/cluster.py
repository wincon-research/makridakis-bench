import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.linalg import cholesky,solve_triangular
from scipy.stats import qmc
from scipy.special import softmax
from functools import lru_cache
from smooth import transf,invert
from bayes import kernels_bma
from mtgp import groups
@lru_cache(maxsize=36)
def cachelin(n,h,m,kpow):
    pars=qmc.Sobol(d=16,scramble=True,seed=34).random_base2(kpow)
    prec=[];pmap=[];det=[];I=np.eye(n)
    for K in kernels_bma(n,h,m,pars):
        L=cholesky(K[:n,:n],lower=True,check_finite=False)
        Li=solve_triangular(L,I,lower=True,check_finite=False)
        u=Li.sum(1);ss=u@u;A=Li.T@Li;au=A.sum(1)/ss
        MM=A-au[:,None]*au[None,:]*ss
        det.append(np.log(L.diagonal()).sum()+.5*np.log(ss))
        prec.append(MM.astype('f').ravel());pmap.append((K[n:,:n]@MM+au).astype('f'))
    return np.stack(prec),np.stack(det),np.stack(pmap)
def linearfc(Z,h,m,kpow=8,rob=True):
    n,d=Z.shape
    if rob:
        # clip aberrant residuals after trend removal and leave-out month estimation
        lm=uniform_filter1d(Z,min(m+1,n),axis=0,mode='reflect')
        R=Z-lm;t=np.arange(n)%m
        med=np.stack([np.median(R[t==j],axis=0) if np.any(t==j) else np.zeros(d) for j in range(m)])
        r=R-med[t];sig=np.median(abs(r),axis=0)*1.48+.15*np.std(r,axis=0)+.03*np.std(Z,axis=0)+1e-7
        Z=Z-(r-r.clip(-3.5*sig,3.5*sig))*np.clip(n/m-2,0,1)
    P,ld,B=cachelin(n,h,m,kpow);dc=Z.mean(0);z=Z-dc;scale=z.std(0)+1e-6;z=(z/scale).astype('f')
    zz=(z[:,None,:]*z[None,:,:]).reshape(n*n,d)
    v=(P@zz).clip(1e-8)/n
    ll=-.5*(n-1)*np.log(v)-ld[:,None]
    p=softmax(.72*ll,axis=0)
    prior=.75/len(p)+.25*p.mean(1,keepdims=True)
    p=softmax(.72*ll+.5*np.log(prior),axis=0)
    return dc+(p[:,None,:]*(B@z)).sum(0)*scale
def norm(z):
 a=z-z.mean(0);std=np.std(a,axis=0)+1e-8
 return a/std,std
def knnmat(Z,k=4,m=12,spec='c'):
    n,d=Z.shape
    lp=uniform_filter1d(Z,min(13,n),axis=0,mode='reflect');high=Z-lp
    z,sc=norm(Z);p,_=norm(lp);r,_=norm(high);a,_=norm(np.diff(Z,axis=0))
    C=(z.T@z)/n;CL=(p.T@p)/n;CH=r.T@r/n;CD=a.T@a/max(1,n-1)
    if spec=='h':sim=.1*C+.6*CH+.3*CD
    elif spec=='l':sim=.45*C+.55*CL
    else:sim=.40*C+.40*CH+.20*CD
    # favor shared short and long-term movement, not coincident opposite trends
    sim=np.maximum(0,sim);np.fill_diagonal(sim,0)
    w=sim**3
    if k<d: w[w<np.sort(w,axis=0)[-k]]=0.
    w/=w.sum(0)+.012
    z2=z@w
    bet=(z*z2).mean(0)/(.15+np.mean(z2*z2,axis=0))
    cf=z2*(sc*bet)
    return cf
def cluster(ys,h=18,m=12,power=.5,group=True,ks=4,spec='c',kpow=8):
    lens=np.array(list(map(len,ys)));out=[None]*len(ys)
    for ids in groups(lens,m,group):
        n=min(lens[ids]);zs=[transf(ys[i],power) for i in ids];Z=np.stack([v[0][-n:] for v in zs],1)
        if len(ids)>2:
            cf=knnmat(Z,ks,m,spec);p=linearfc(np.column_stack([cf,Z-cf,Z]),h,m,kpow)
            f,r,b=np.split(p,3,axis=1);res=.85*(f+r)+.15*b
        else:res=linearfc(Z,h,m,kpow)
        for j,i in enumerate(ids):out[i]=invert(res[:,j],zs[j][1],zs[j][2],power)
    return np.stack(out)
