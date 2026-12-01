import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.linalg import cho_factor,cho_solve
from panel import findcal
from smooth import local,transf,invert,smooth
def factorpred(F,h,m,CC,mode):
    # jointly regularized seasonal and inferred trading-day effects for high-frequency factor
    n=len(F);t=np.arange(n+h);d=t[:,None]-t
    kmonth=(d%m==0)*1.
    kper=np.cos(d*2*np.pi/m); ksemi=np.cos(d*4*np.pi/m)
    K=(kmonth*.8+kper*.4+ksemi*.15)*(.65+.35*np.exp(-abs(d)/36))
    if 'x' in mode:
        K+=np.cos(2*np.pi*d*(365.25/12/7))*0.55
        if CC.shape[1]: K+=.65*(CC@CC.T)
    if 'q' in mode:
        # stochastic quasi-periodic high frequency component, centred on common calendar rhythms
        K+=np.cos(2*np.pi*d/3)*np.exp(-abs(d)/11)*.7
    if 'z' in mode: K=kmonth*.75+kper*.4+ksemi*.15
    A=K[:n,:n]+np.eye(n)
    p=K[n:,:n]@np.linalg.solve(A,F)
    return p
def factor(ys,h=18,m=12,power=.5,spec='bxq',dim=3):
    lens=np.array(list(map(len,ys)));pr=[None]*len(ys)
    for n in np.unique(lens):
        ids=np.where(lens==n)[0]; data=[transf(ys[i],power) for i in ids];Z=np.stack([a[0] for a in data],1); D=len(ids)
        if D>=4 and n>=m:
            lm=uniform_filter1d(Z,min(m+1,n),axis=0,mode='reflect')
            r=Z-lm;sig=np.std(r,0)+1e-6;rr=r/sig
            U,S,V=np.linalg.svd(rr,full_matrices=False)
            # Ignore smaller PCs and shrink loadings to correct in-sample inflation
            S0=max(np.sqrt(n),np.sqrt(D));th=S0*(1.+(min(n,D)/max(n,D))**.5*.45)
            k=min(dim,int(np.sum(S>th)))
            if 'a' in spec:k=min(dim,len(S))
            if k:
                load=(V[:k]*(S[:k]*np.sqrt(np.maximum(0,1-(S0/S[:k])**2)) /np.sqrt(n))[:,None])*sig
                F=U[:,:k]*np.sqrt(n)
                cc=findcal(Z,h,m)[0] if 'x' in spec else np.empty((n+h,0))
                fp=factorpred(F,h,m,cc,spec)
                rec=F@load; fu=fp@load
            else: rec=0*Z; fu=np.zeros((h,D))
        else: rec=0*Z;fu=np.zeros((h,D))
        for j,i in enumerate(ids):
            z,scale,mn=data[j]
            p=local(z-rec[:,j],h,m,spec[0])+fu[:,j]
            pr[i]=invert(p,scale,mn,power)
    return np.array(pr)
