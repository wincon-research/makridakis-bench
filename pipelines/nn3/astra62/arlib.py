import numpy as np
from scipy.ndimage import uniform_filter1d
from smooth import trendfit,transf,invert,local
from mtgp import groups
def sh_ar(Z,h,m,order,lam,localw=.5,scales='b',vols=None):
    n,d=Z.shape;t=np.arange(n);ts=np.arange(n,n+h);a=np.zeros_like(Z)
    sf=np.zeros((h,d));levels=[];base=[]
    for i in range(d):
        tr,s,noise,sh=trendfit(Z[:,i],m,2.5)
        sf[:,i]=s[ts%m];a[:,i]=Z[:,i]-s[t%m]
        # partial de-trending by a slowly adaptive causal level; include flat and mean-reverting cases
        if scales=='s':alpha=.005
        elif scales=='f':alpha=.14
        else:alpha=.05
        al=alpha
        level=np.empty(n);level[0]=np.mean(a[:min(8,n),i])
        for j in range(1,n):
            level[j]=level[j-1]+al*np.clip(a[j-1,i]-level[j-1],-4*noise,4*noise)
        last=level[-1]+al*np.clip(a[-1,i]-level[-1],-4*noise,4*noise)
        a[:,i]-=level
        levels.append(last);base.append(al)
    scale=np.std(a,axis=0)+1e-4
    if vols is None:vols=scale
    aa=a/scale
    # pad short prefixes for initial lag vectors; season lags encouraged, others decay
    order=min(order,max(5,n//2));pad=np.pad(aa,((order,0),(0,0)),mode='constant')
    X=np.stack([pad[order-j-1:-j-1] for j in range(order)],axis=-1)
    w=np.clip(np.arange(n)/order,.01,1.)[:,None]
    k=np.arange(1,order+1);dec=.5+1.5*np.sqrt(k)
    dec[(k%m==0)]=1.; dec[0]=.5
    G=[];V=[]
    for i in range(d):
        x=X[:,i];y=aa[:,i]
        wg=w[:,0]/np.maximum(1,abs(y)/2.5)
        G.append((x.T*wg)@x/n);V.append((x.T*wg)@y/n)
    G=np.stack(G);V=np.stack(V)
    # Pool autoregressive shapes over series with similar autocorrelation and seasonality.
    rho=np.mean(aa[1:]*aa[:-1],axis=0)/(np.mean(aa**2,0)+1e-9)
    di=abs(rho[:,None]-rho)
    wt=np.exp(-2.5*di**2/.25);wt/=wt.sum(1,keepdims=True)
    baseG=(wt@G.reshape(d,-1)).reshape(G.shape);baseV=wt@V
    totalG=(1-localw)*baseG+localw*G+np.diag(dec*lam)[None]
    co=np.linalg.solve(totalG,((1-localw)*baseV+localw*V)[:,:,None])[:,:,0]
    hist=aa[-order:].T[:,::-1].copy();lev=np.array(levels);pred=[]
    for j in range(h):
        r=np.clip(np.sum(co*hist,axis=-1),-3.5,3.5)
        p=lev+r*scale+sf[j]
        pred.append(p);hist=np.roll(hist,1,axis=1);hist[:,0]=r;lev=lev+np.array(base)*r*scale
    return np.stack(pred)
def arpred(ys,h=18,m=12,power=.5,group=False,order=24,lam=.08,localw=.5,scales='b'):
    lens=np.array(list(map(len,ys)));out=[None]*len(ys)
    for ids in groups(lens,m,group):
        n=min(lens[ids]);zs=[transf(ys[i],power) for i in ids];Z=np.stack([v[0][-n:] for v in zs],1)
        p=sh_ar(Z,h,m,order,lam,localw,scales)
        for j,i in enumerate(ids):out[i]=invert(p[:,j],zs[j][1],zs[j][2],power)
    return np.stack(out)
