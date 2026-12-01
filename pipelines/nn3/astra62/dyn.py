import numpy as np
from scipy.ndimage import uniform_filter1d
from panel import findcal
from smooth import local,transf,invert
from gplib import gp
from factor import factorpred
def cpred(a,h,m,method='avg',CC=None):
    # Use a mixture of integrated trend/seasonal GP and robust local linear forecasts for latent factors
    n=len(a)
    if np.std(a)<1e-8:return np.full(h,np.mean(a))
    if method=='reg':return local(a,h,m,'b')
    if method=='flat':return np.resize([np.median(a[k::m]) for k in np.arange(n,n+m)%m],h)
    off=5*(a.max()-a.min())-a.min()
    pg=gp(a+off,h,m,1,student=2.7,cal=CC)-off
    if method=='gp':return pg
    return .55*pg+.45*local(a,h,m,'b')
def dynpred(ys,h=18,m=12,spec='pc',power=.5,kmax=5):
    lens=np.array(list(map(len,ys)));out=[None]*len(ys)
    for n in np.unique(lens):
        ids=np.where(lens==n)[0];data=[transf(ys[i],power) for i in ids];Y=np.stack([a[0] for a in data],1)
        D=len(ids);mu=np.mean(Y,axis=0);Z=Y-mu
        sig=np.std(np.diff(Z,axis=0),axis=0)*.6+np.std(Z,axis=0)*.4+1e-7
        A=Z/sig;CC=None
        if 'x' in spec and D>=4: CC=findcal(Z,h,m)[0]
        if D>=3 and n>=m+2:
            # extract a few joint series with common direction of motion.
            if 'd' in spec: sample=np.diff(A,axis=0)
            elif 't' in spec: sample=uniform_filter1d(A,m+1,axis=0,mode='reflect')+.15*A
            else: sample=A
            U,S,V=np.linalg.svd(sample,full_matrices=False)
            rank=min(kmax,len(S)-1)
            thr=np.median(S)*max(1,1.2*(min(n,D)/max(n,D))**.5)+.0001
            shrink=np.clip(1-thr**2/S[:rank]**2,.01,1)
            V=V[:rank]
            F=A@V.T
            fp=np.stack([cpred(F[:,k],h,m,'avg',CC) for k in range(rank)],1)
            resid=(A-(F*shrink)@V)*sig; fut=((fp*shrink)@V)*sig
        else:resid=Z;fut=np.zeros((h,D))
        for j,i in enumerate(ids):
            a=resid[:,j];p=cpred(a,h,m,'avg',None)+fut[:,j]+mu[j]
            out[i]=invert(p,data[j][1],data[j][2],power)
    return np.stack(out)
