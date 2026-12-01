import numpy as np
from base import baseline
def robust_line(t,z,w,rob=2):
    for k in range(rob+1):
        sw=w/(w.sum()+1e-16);tm=sw@t;zm=sw@z
        b=(sw*(t-tm))@(z-zm)/(sw@(t-tm)**2+1e-12);a=zm-b*tm
        if k<rob:
            e=np.abs(z-a-b*t);sigma=max(np.median(e),sw@e*.65,.0001);w=w*np.minimum(1,2.5*sigma/(e+1e-8))
    return a,b
def decomp(y,s):
    z=np.log(y);n=len(z);t=np.arange(n);idx=t%s
    if n>s:
        kern=np.r_[.5,np.ones(s-1),.5]/s;ma=np.convolve(z,kern,'valid');dz=(z[s//2:n-s//2]-ma)
        # fill endpoints by extending centered MA with a local trend
        b=np.median(z[s:]-z[:-s])/s
        bp=(np.median(z[s:s*3]-z[:s*2])/s if n>=3*s else b)
        be=(np.median(z[-2*s:]-z[-3*s:-s])/s if n>=3*s else b)
        d=np.r_[ma[0]+np.arange(-s//2,0)*bp,ma,ma[-1]+np.arange(1,s//2+1)*be]
        e=z-d
    else:e=z-z.mean()
    return z,t,idx,e
def seasonal(z,t,idx,e,s,half,shrink=True):
    n=len(z);w=2**((t-n+1)/(s*half));ss=np.zeros(s);nn=np.zeros(s)
    for k in range(s):
        mask=idx==k
        if np.any(mask):
            v=e[mask];wt=w[mask];nn[k]=wt.sum()
            if len(v)>4:
                v=np.clip(v,np.median(v)-2.5*np.median(abs(v-np.median(v)))-.005,np.median(v)+2.5*np.median(abs(v-np.median(v)))+.005)
            ss[k]=np.average(v,weights=wt)
    ss-=ss.mean();e2=e-ss[idx];sig2=np.average(np.minimum(e2**2,(np.median(np.abs(e2))*3+.001)**2),weights=w)
    power=np.mean(ss**2);noise=sig2*max(1,1/sum(w)**2*(w@w)*s*n)/max(np.mean(nn),1) # approximate
    factor=np.clip(1-.70*noise/(power+.000001),0,1) if shrink else 1.
    return ss*factor,factor,np.sqrt(max(sig2,1e-8))
def local_set(y,s,h,details=False):
    z,t,idx,e=decomp(y,s);n=len(y);u=np.arange(1,h+1);fi=(n+u-1)%s
    dic={}
    for sea,half in [('stable',6.),('dynamic',1.4)]:
        ss,factor,noise=seasonal(z,t,idx,e,s,half)
        x=z-ss[idx];tt=(t-n+1)/s;T=u/s
        level_slope=[]
        for hl in [.35,.85,2.,8.]:
            a,b=robust_line(tt,x,2**(tt/hl));level_slope.append((a,b))
        (a0,b0),(a1,b1),(a2,b2),(a3,b3)=level_slope
        # trend-removed exponential smoothing with recent-window level, detect isolated outliers
        bL=.6*b2+.4*b3
        bR=(b0*.25+b1*.75)
        elist=[]
        for b in [0.,bL,bR]:
            xd=x-tt*b;sm=[];ms=[]
            for hl in [.10,.30,.70,1.5]:
                ww=2**(tt/hl)
                sm.append(np.average(xd,weights=ww));ms.append(np.average((xd-sm[-1])**2,weights=ww)**.5)
            elist.append(sm)
        short,med,lng,last=elist[0]
        bv=(noise**2)*.75
        # extrapolated absolute / log trends blend, limiting extreme trend magnitudes.
        bfull=(b1+b2+b3)/3
        def extend(a,b,dc,bias=bv,linear=.30):
            drift=b*(1-np.exp(-dc*T))/dc if dc>0 else b*T
            drift=np.clip(drift,-1.3,1.5)
            return np.exp(a+ss[fi]-bias)*((1-linear)*np.exp(drift)+linear*np.maximum(.25,1+drift))
        for k,(a,b,d) in {
         'flat':(.55*short+.45*med,0,0),
         'const':(.35*med+.45*lng+.2*last,0,0),
         'rw':(x[-1]*.68+short*.32, bR*.30,1.),
         'trend':(.40*elist[1][0]+.45*elist[1][1]+.15*elist[1][2],bL,.32),
         'global':(.5*elist[1][1]+.40*elist[1][2]+.1*a3,bL,0),
         'damp':(.5*elist[2][0]+.5*elist[2][1],bR,.8),
         'damp2':(.4*a0+.6*a1,.6*bR+.4*bL,.4),
         'linear':(.5*elist[1][0]+.5*elist[1][1],bfull,.45),
         'react':(.7*short+.3*x[-1],.35*bL+.40*bR,.55),
         'shrink':(.5*med+.25*short+.25*lng,.25*bL,.7),
        }.items():dic[sea+'_'+k]=extend(a,b,d)
        if sea=='stable':aux=(ss,x,level_slope,elist,bv,factor)
    dic['naive']=np.full(h,y[-1]);dic['snaive']=np.resize(y[-s:],h);dic['base']=baseline(y,s,h)
    if details:return dic,aux
    return dic
