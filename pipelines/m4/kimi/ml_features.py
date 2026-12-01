import numpy as np
from numba import njit

LAGS=np.array([0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,17,18,23,24,25,29,35,36,47,48],np.int64)
NF=66

@njit
def row_features(obs,k,h,m,fq,cat):
    c=len(obs); f=np.zeros(NF,np.float32)
    recent=obs[-min(c,max(12,2*m)):]
    scale=np.mean(np.abs(recent))
    if not np.isfinite(scale) or scale<1e-8: scale=max(np.mean(np.abs(obs)),1e-8)
    for j in range(len(LAGS)):
        ix=c-1-LAGS[j]
        if ix<0:ix=0
        f[j]=obs[ix]/scale
    pos=len(LAGS)
    for w in [3,6,12,24,48]:
        z=obs[-min(c,w):];f[pos]=np.mean(z)/scale;pos+=1
    for w in [6,12,24]:
        z=obs[-min(c,w):];f[pos]=np.std(z)/scale;pos+=1
    for w in [12,24]:
        z=obs[-min(c,w):];f[pos]=np.min(z)/scale;f[pos+1]=np.max(z)/scale;pos+=2
    for w in [6,12,24]:
        nn=min(c,w);xb=(nn-1)/2.;yb=np.mean(obs[-nn:]);cov=0.;var=0.
        for t in range(nn):cov+=(t-xb)*(obs[c-nn+t]-yb);var+=(t-xb)**2
        f[pos]=(cov/var)/scale if var>0 else 0.;pos+=1
    # Dynamic seasonal and recent lags.
    for lag in [m,2*m,3*m]:
        ix=c-lag
        if ix<0:ix=0
        f[pos]=obs[ix]/scale;pos+=1
    base=obs[c-m+((k-1)%m)] if m>1 and c>=m else obs[-1]
    f[pos]=base/scale;pos+=1
    f[pos]=np.log1p(c);pos+=1
    f[pos]=k;pos+=1
    f[pos]=k/max(h,1);pos+=1
    f[pos]=np.log1p(m);pos+=1
    f[pos]=h;pos+=1
    f[pos]=np.log1p(scale);pos+=1
    f[pos]=np.sin(2*np.pi*((c+k-1)%m)/m) if m>1 else 0.;pos+=1
    f[pos]=np.cos(2*np.pi*((c+k-1)%m)/m) if m>1 else 1.;pos+=1
    # Level changes and volatility normalized by level.
    f[pos]=(obs[-1]-obs[max(0,c-1-m)])/scale;pos+=1
    f[pos]=(obs[-1]-obs[0])/scale;pos+=1
    for j in range(6):f[pos+j]=1. if fq==j else 0.
    pos+=6
    for j in range(6):f[pos+j]=1. if cat==j else 0.
    return f,base,scale

@njit
def make_series_rows(y,h,m,fq,cat,mode):
    # mode 0: leakage-free training for last-h validation; 1: validation inference;
    # mode 2: final training; 3: final inference.
    n=len(y); maxrows=2*h if mode==0 or mode==2 else h
    X=np.zeros((maxrows,NF),np.float32);target=np.zeros(maxrows,np.float32)
    base=np.zeros(maxrows);scale=np.zeros(maxrows);steps=np.zeros(maxrows,np.int64)
    nr=0
    if mode==1 or mode==3:
        c=n-h if mode==1 else n
        for k in range(1,h+1):
            f,b,s=row_features(y[:c],k,h,m,fq,cat)
            X[nr]=f;base[nr]=b;scale[nr]=s;steps[nr]=k;target[nr]=y[c+k-1] if mode==1 else 0.;nr+=1
    else:
        for k in range(1,h+1):
            latest=n-h-k if mode==0 else n-k
            for rep in range(2):
                c=latest-rep*h
                if c<6:continue
                f,b,s=row_features(y[:c],k,h,m,fq,cat)
                X[nr]=f;base[nr]=b;scale[nr]=s;steps[nr]=k
                target[nr]=(y[c+k-1]-b)/s;nr+=1
    return X[:nr],target[:nr],base[:nr],scale[:nr],steps[:nr]
