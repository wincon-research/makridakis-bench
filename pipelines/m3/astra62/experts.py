import numpy as np
from numba import njit
from common import FREQ,CAT
@njit(cache=True)
def slope(y):
    n=len(y)
    if n<2:return 0.
    t=np.arange(n)-.5*(n-1)
    return np.dot(t,y)/np.dot(t,t)
@njit(cache=True)
def sd(y):
    return np.std(y)+1e-8
@njit(cache=True)
def decomp(y,m):
    n=len(y);s=np.zeros(m);lasts=np.zeros(m);feat=np.zeros(5)
    if m==1 or n<2*m:return s,lasts,feat
    idx=np.arange(n)%m;d=np.zeros(n);half=m//2
    # centered moving average, extrapolate for endpoints
    for i in range(n):
        j=min(max(i,half),n-1-half)
        d[i]=y[i]-(np.mean(y[j-half:j-half+m])+np.mean(y[j-half+1:j-half+m+1]))*.5
        if i!=j:
            a=max(0,j-m);b=min(n,j+m+1)
            d[i]-=(i-j)*slope(y[a:b])
    w=np.exp((np.arange(n)-n+1)/(m*5.))
    # sensitive to outliers: cap individual seasonal detrended observations
    lim=max(np.median(np.abs(d))*4.5,np.std(d)*1.5)+1e-7
    p=np.clip(d,-lim,lim)
    for j in range(m):
        sel=idx==j;s[j]=np.sum(w[sel]*p[sel])/np.sum(w[sel])
    amp=np.mean(s*s);err=np.mean((p-s[idx])**2);total=np.mean(p*p)+1.e-12
    # evidence of reproducibility across years
    rho=np.dot(p[m:],p[:-m])/(np.sqrt(np.sum(p[m:]**2)*np.sum(p[:-m]**2))+1e-10)
    sh=max(0,1-err/max(1e-10,amp)/max(1.25,min(7.,n/m)-1))**.75
    s-=np.mean(s);lasts=s.copy();s*=sh
    feat[:]=np.array([sh,rho,amp/total,err/total,min(1.,lim/(sd(y)))])
    return s,lasts,feat
@njit(cache=True)
def one_transform(y,m,h):
    n=len(y);t=np.arange(h)+1
    s,sfull,f=decomp(y,m); k=(n+np.arange(h))%m;sea=s[k];idx=np.arange(n)%m
    z=y-s[idx]; dx=np.diff(z);zlast=z[-1];noise=sd(dx) if n>1 else .001
    scl=max(.001,np.mean(np.abs(z-z[-1])),noise)
    f2=np.zeros(38)
    f2[:5]=f;f2[5:10]=np.array([np.std(y),np.std(z),noise,zlast,scl])
    ex=np.zeros((h,22))
    ex[:,0]=y[-1]
    ex[:,1]=zlast+sea
    ex[:,2]=np.mean(z[-min(n,max(m,h//2)):])+sea
    drift=(z[-1]-z[0])/max(1,n-1)
    glob=slope(z);local=slope(z[-min(n,max(5,h*2)):])
    # SES blend: one-step multi-alpha optimization, modest regularization
    aa=np.array([.08,.2,.4,.65,.9,.9999])
    levels=np.zeros(len(aa));loss=np.zeros(len(aa))
    for j in range(len(aa)):
        lv=z[0];e=0.
        for i in range(1,n):
            d=z[i]-lv;e+=abs(d)*min(1,(i+.5)/(3+.5/aa[j]));lv+=aa[j]*d
        loss[j]=e/max(n-1,1);levels[j]=lv
    wl=(loss.min()+.08*noise+1e-6)/(loss+.08*noise+1e-6)
    wl=wl**min(18.,max(2.,.5*n));wl/=wl.sum()
    lv=np.dot(wl,levels);a=np.dot(wl,aa)
    ex[:,3]=lv+sea
    ex[:,4]=lv+sea+.5*glob*(t+(1-a)/a)
    ex[:,5]=lv+sea+.5*drift*t
    ex[:,6]=lv+sea+local*np.cumsum(.94**t)
    ex[:,7]=lv+sea+glob*t
    ex[:,8]=lv+sea+np.median(dx)*t if n>1 else lv+sea
    # local vs long trend estimates with recency and robust differences
    for j,wsize in enumerate((max(3,h//2),max(5,h),h*3)):
        zz=z[-min(n,wsize):]
        sl=slope(zz)
        ex[:,9+j]=np.mean(zz)+sl*(len(zz)-1)*.5+sl*np.cumsum(.91**t)+sea
    # optimized damped Holt using small fixed grid, robust in-sample error
    slopes=np.array([.0,.08,.28,.6])
    lvls=np.zeros(24);slps=np.zeros(24);ll=np.zeros(24);cnt=0
    for aj in aa:
        for bj in slopes:
            b=slope(z[:min(n,max(3,h//2))]) if bj>0 else 0.
            l=z[0];e=0.
            for i in range(1,n):
                v=l+.94*b;d=z[i]-v
                e+=min(1.,i/4)*np.abs(d)
                l=v+aj*d;b=.94*b+bj*aj*d
            ll[cnt]=e/max(1,n-1);lvls[cnt]=l;slps[cnt]=b;cnt+=1
    ww=((ll.min()+.08*noise+1e-6)/(ll+.08*noise+1e-6))**min(20.,max(2.,.6*n))
    ww/=ww.sum();l=np.dot(lvls,ww);b=np.dot(slps,ww)
    ex[:,12]=l+b*np.cumsum(.94**t)+sea
    ex[:,13]=l+b*t+sea;ex[:,14]=l+b*np.cumsum(.83**t)+sea
    # standardized seasonal naive variants; include local trend extrapolation
    ex[:,15]=y[np.maximum(0,n-m+np.arange(h)%m)]
    ex[:,16]=lv+sea+.5*(sfull[k]-sea)
    ex[:,17]=lv+sea*.4
    ex[:,18]=np.mean(z)+sea
    ex[:,19]=np.mean(z[-min(n,h*2):])+sea
    ex[:,20]=np.median(z[-min(n,h):])+sea
    ex[:,21]=lv+sea+max(-noise,min(local,noise))*np.cumsum(.8**t)
    f2[10:18]=np.array([drift,glob,local,a,lv-zlast,l-zlast,b,noise/(np.std(z)+1e-6)])
    if n>=3:
        f2[18]=np.mean(dx[1:]*dx[:-1])/(np.mean(dx**2)+1.e-9)
        f2[19]=np.median(dx);f2[20]=np.mean(np.abs(dx)); f2[21]=np.max(np.abs(dx))
    for j,wsize in enumerate((3,6,12,24)):
        zz=z[-min(n,wsize):];f2[22+j]=slope(zz);f2[26+j]=np.mean(zz)-zlast
    f2[30:34]=np.array([zlast-np.max(z),zlast-np.min(z),sd(z[-min(n,h):])/sd(z),np.mean(z)-zlast])
    f2[34:38]=np.array([np.max(np.abs(y-z)),l-loss.min(),np.std(slps),np.mean(z[:max(1,n//3)])-zlast])
    return ex,f2
@njit(cache=True)
def make(y,m,h):
    last=max(1e-4,np.abs(y[-1]))
    v1=y/last
    log=np.arcsinh(v1/.075)
    p1,f1=one_transform(v1,m,h);p2,f2=one_transform(log,m,h)
    # return expert log-like forecasts, expressed as difference to latest
    p1=np.arcsinh(p1/.075)-log[-1];p2=p2-log[-1]
    p=np.concatenate((p1,p2),axis=1)
    return p,np.concatenate((f1,f2))
def extras(r, n):
    return [n,r['horizon'],r['season_length'], FREQ.index(r['frequency']) if r['frequency'] in FREQ else 3, CAT.index(r['category']) if r['category'] in CAT else 5]
def features(y,r):
    p,v=make(np.ascontiguousarray(y),r['season_length'],r['horizon'])
    anchor=max(1e-4,abs(y[-1]));z=np.arcsinh(y/(.075*anchor))
    # scale forecast errors to learn across series
    scl=np.clip(.5*np.std(z[-max(4,2*r['horizon']):])+.6*np.mean(np.abs(np.diff(z))) if len(z)>1 else .1,.012,1.)
    feat=np.array([*extras(r,len(y)),*v,np.log(anchor),z[-1],scl,*list((z[-1]-z[np.maximum(0,len(z)-1-np.array([1,2,3,4,6,8,12,16,18,24,36]))])/scl)])
    return p,feat,scl,anchor
