import numpy as np
def base(y,m,h):
    y=np.asarray(y,dtype=float)
    n=len(y); k=np.arange(1,h+1)
    if n==1:return np.repeat(y,h)
    # local seasonal indices, via centered yearly deviations
    s=np.ones(m); z=y
    if m>1 and n>=2*m and np.min(y)>0:
        l=np.log(y); idx=np.arange(n)
        smooth=np.convolve(np.pad(l,(m//2,m//2),mode='edge'),np.ones(m)/m,'valid')[:n]
        d=l-smooth; s=np.array([np.mean(d[idx%m==j][-8:]) for j in range(m)])
        e=d-s[idx%m]; strength=np.clip(1-1.15*np.var(e)/(1e-12+np.var(d)),0,1)
        s=np.exp((s-np.mean(s))*strength**0.5)
        z=y/s[idx%m]
    d=np.diff(z); noise=np.mean(d*d)+1.e-10
    alpha=np.clip(1-np.sum(d[1:]*d[:-1])/-noise/max(1,n-2)*-1,0.15,1.) if False else np.clip(1+2*np.mean(d[1:]*d[:-1])/noise,.18,1.) if n>=3 else .6
    level=z[0]
    for v in z[1:]:level+=alpha*(v-level)
    w=min(n,20 if m<12 else 36); slope=np.polyfit(np.arange(w),z[-w:],1)[0]
    drift=.5*slope+.15*(z[-1]-z[0])/(n-1)
    pred=(level+drift*np.cumsum(.94**k))*s[(n+k-1)%m]
    if min(y)>=0:pred=pred.clip(max(0,.4*min(y)),2*max(y)+1)
    return pred
