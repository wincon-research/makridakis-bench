import numpy as np
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.linalg import solve
from stat_core import slope, hubavg, logscale, fill

def wtmedian(x,w,smooth=True):
    j=np.argsort(x);x=x[j];w=w[j]
    wc=np.cumsum(w)
    if smooth:
        # Mid-rank interpolation makes short-window tilted medians less jumpy.
        return np.interp(.5*wc[-1],wc-.5*w,x)
    return x[np.searchsorted(wc,.5*wc[-1])]

def robust_line(x,w=None,it=3):
    n=len(x); z=np.arange(-n+1,1,dtype=float)
    if w is None:w=np.ones(n)
    base=w.copy()
    b=0.
    a=np.mean(x)
    for _ in range(it):
        m=np.average(z,weights=w);q=np.average(x,weights=w)
        zz=z-m
        b=(w*zz)@(x-q)/((w*zz)@zz+1.e-10)
        a=q-m*b
        res=x-a-b*z
        sig=max(.006,1.4826*np.median(abs(res)),.20*np.std(res))
        w=base*np.minimum(1,1.65*sig/np.maximum(.0001,np.abs(res)))
    return a,b,sig

def decomp(z,s,seas_age=3.,periods=8,decay=True):
    n=len(z); t=np.arange(-n,0)
    if n < s+4:
        sm=median_filter(z,size=max(3,min(s//2*2+1,n//2*2-1)),mode='nearest')
        sc=max(.006,.75*np.std(z-sm))
        return np.zeros(s),z,sm,0.,0.,sc
    n1=n//s*s; x0=z[-n1:].reshape(-1,s)
    yoy=z[s:]-z[:-s]
    d=hubavg(yoy,np.exp2(np.arange(-len(yoy)+1,1)/(max(seas_age,1.5)*s)))/s
    # log seasonal profile estimated using fully observed blocks and, when possible,
    # a short band-local trend (only training history).
    zz=z-d*t
    weights=np.exp2((t+1)/(seas_age*s))
    ss = np.zeros(s)
    for repe in range(4):
        rr=zz-ss[t%s]
        pad=np.pad(rr,(s//2,s//2),mode='edge')
        sma=np.convolve(pad,np.r_[.5,np.ones(s-1),.5]/s,'valid')
        r2=rr-sma
        mad=max(.016,1.4826*np.median(np.abs(r2-np.median(r2))),.38*np.std(r2))
        sm0=zz-np.clip(r2,-2.6*mad,2.6*mad)-ss[t%s]
        sma=np.convolve(np.pad(sm0,(s//2,s//2),mode='edge'),np.r_[.5,np.ones(s-1),.5]/s,'valid')
        raw=zz-sma
        for j in range(s):
            ok=(t%s==j)&(t>=-s*periods)
            ss[j]=hubavg(raw[ok],weights[ok]) if sum(ok)>=3 else np.average(raw[ok],weights=weights[ok])
        ss-=np.mean(ss)
    rr=z-ss[t%s]
    if n//s>=2:
        rank=(np.arange(-n1,0)//s)
        patt=(z[-n1:] - d*t[-n1:]).reshape(-1,s)
        patt-=patt.mean(axis=1,keepdims=True)
        # Discount long-regime phase shifts, and reduce attenuation for a
        # replicable profile across recent cycles.
        a1=patt[-min(4,len(patt)):]
        l1=np.array([np.mean(a1[np.arange(len(a1))!=j],axis=0)@a1[j]/s for j in range(len(a1))])
        csig=max(0.,np.median(l1))
        noiz=np.mean(np.clip((a1-a1.mean(axis=0))**2,None,.9))
        rel=csig/(csig+noiz/max(1.,len(a1)-1)+.00010)
        if decay:
            # More recent years may represent changes in seasonality.
            wm=np.exp2(np.arange(-len(patt)+1,1)/max(.85,seas_age*.8))
            rec=np.average(patt,axis=0,weights=wm)
            ss=.75*ss+.25*rec
    else:
        rel=.18
    strength=np.std(ss)
    base=.42 if s>=8 else .12
    shrink=np.clip(base+(1.-base)*rel,.10,1.)
    ss*=shrink
    rr=z-ss[t%s]
    rsm=median_filter(rr,size=s//2*2+1,mode='nearest')
    resid=rr-rsm
    sc=max(1.4826*np.median(abs(resid-np.median(resid))),np.std(resid)*.67,.006)
    return ss,rr,rsm,rel,strength,sc

def arfit(x,p=1,w=None,penalty=.1):
    n=len(x)
    if n<=p+2:return np.zeros(p)
    a=np.array([x[p-k-1:n-k-1] for k in range(p)]).T
    b=x[p:]
    if w is not None:
        w=np.sqrt(w[p:])
        a*=w[:,None];b=b*w
    adj=max(.000001,np.trace(a.T@a)/p)*penalty
    return solve(a.T@a+np.eye(p)*adj,a.T@b,assume_a='pos')

def empirical(z,s,h,variant='cond',dec=None):
    n=len(z); t=np.arange(-n,0); l=np.arange(h)
    if dec is None:dec=decomp(z,s)
    sea,x,sm,rel,strength,sc=dec
    hw=variant in ('condf','condf2','condf3')
    nt=min(n,max(3,round(s*(.85 if hw else 1.75))))
    e,b,sig=robust_line(x[-nt:],np.exp2(np.arange(-nt+1,1)/(s*1.2)))
    _,b2,_=robust_line(x[-min(n,4*s):])
    if variant in ('cond0','condu','condn'):
        d=0.
    else:
        d=.38*b+.29*b2
        d=np.clip(d,-.65/s,.65/s)
        d*=max(.2,1.0-min(1.,2.*sc))
    if s<=4 and sc<.08 and variant not in ('cond0','condu','condn'):
        d=(d+.24*b)
    e=wtmedian(x[-nt:]-d*np.arange(-nt+1,1),np.ones(nt))
    p=np.zeros(h)
    dd=np.zeros(len(z))
    p0=np.zeros(h)
    # Time-varying uncertainty and optional same-phase alignment.
    # Instead of forecasting an arithmetic mean, compute the empirical
    # weighted median of plausible forecast outcomes using inverse target weights.
    if variant in ('condf','condf2','condf3'):
        half=s*.46; maxlen=s*3
    elif variant in ('cond0','cond','condn'):
        half=s*1.12; maxlen=s*6
    else:
        half=s*1.7; maxlen=s*8
    w0=np.exp2((t+1)/half)*(t>=-maxlen)
    use_detrend=variant not in ('condu','condf3')
    c=np.clip(sc,.018,.80)
    tilt={'condn':0.,'condf2':1.48,'condf3':.85,'condu':1.05}.get(variant,1.0)
    if use_detrend:
        a=e+np.clip(x-sm,-3.8*c,3.9*c)
        # Keep deviations of recent local levels; old levels are translated to today's level.
        a+=(np.clip(sm-e,-2.8*c,2.8*c)*(np.exp2((t+1)/(s*1.4))))*.46
    else:
        a=x.copy()
    for j in range(h):
        same=(t%s==j%s)
        ws=w0*(1.+(5.9 if s==12 else 2.65)*rel*same)
        ws*=np.exp(-tilt*np.clip(a-e,-2.1,2.1))
        pred=wtmedian(a,ws) + sea[j%s]+d*(1-np.exp2(-(j+1)/(1.27*s)))*(1.27*s)/np.log(2.)
        if variant!='condu':
            local=wtmedian(x[-min(n,max(2,s//3)):],np.ones(min(n,max(2,s//3))))
            pred+=.20*np.exp2(-(j+1)/(s*.4))*(local-e)
        p[j]=pred
    return p

def predictor(z,s,h,dec=None,name='level'):
    n=len(z);t=np.arange(-n+1,1);steps=np.arange(1.,h+1);phi=np.arange(h)%s
    if dec is None:dec=decomp(z,s)
    sea,x,sm,rel,strength,sc=dec
    z0=x-np.mean(x[-min(n,3*s):])
    sig=max(.003,sc)
    if name.startswith('inter'):
        start_x=x
        if name=='interstrong': sea=sea/(.42+.58*rel if s>=8 else .12+.88*rel); x=z-sea[np.arange(-n,0)%s]
        # Independent seasonal-location model, accounting for changing base level.
        time=np.arange(-n,0)
        s0=np.exp2((time+1)/((.95 if name=='interf' else 2.4)*s))
        center=np.zeros(n)
        offsets=np.arange(-s//2,s//2+1)
        # Center each occurrence of a phase using neighboring observations,
        # reducing the effect of rolling-shutdown changes in annual shape.
        for j in range(n):
            ids=np.clip(j+offsets,0,n-1)
            center[j]=hubavg(x[ids],np.ones(len(ids)))
        k=min(n,max(2,round(s*.65)))
        e,b,_=robust_line(x[-min(n,2*s):],np.exp2(np.arange(-min(n,2*s)+1,1)/s))
        level=hubavg(x[-k:],np.exp2(np.arange(-k+1,1)/(s*.7)))+.36*b*k
        amp=np.clip(.50+.38*rel,0,.96)
        a=z-center
        med=wtmedian(x[-min(n,2*s):],np.ones(min(n,2*s)))
        vals=[]
        for j in range(s):
            ok=(time%s==j)
            adj=wtmedian(a[ok],s0[ok]*np.exp(-.72*np.clip(a[ok]-np.median(a[ok]),-2.1,2.1))) if np.any(ok) else 0.
            vals.append((1-amp)*sea[j]+amp*adj)
        vals=np.array(vals); vals-=.86*vals.mean()
        bias=.8*sig**2
        dd=0. if name=='interf' else b*.47
        dterm=dd*steps/(1+steps/(s*.92))
        return level+vals[phi]+dterm-bias

    # Multiscale level projection. Selectively trust the slope when it
    # is reproducible across timescales, not just a seasonal acceleration.
    def lin(period,decay=1.):
        k=min(n,max(3,round(s*period)))
        return robust_line(x[-k:],np.exp2(t[-k:]/(decay*s)))
    a1,b1,r1=lin(.7)
    a2,b2,r2=lin(1.5)
    a3,b3,r3=lin(3.1,1.6)
    a4,b4,r4=lin(6.,2.7)
    sr=np.sqrt(np.mean(np.clip((x-sm)**2,0,.8)))
    if n>=s+1:
        yd=x[s:]-x[:-s]
        yd0=hubavg(yd[-s:],np.exp2(np.arange(-min(s,len(yd))+1,1)/s))/s
    else:
        yd0=b2
    drift=.1*b1+.34*b2+.32*b3+.15*yd0+.09*b4
    # If the end of this series is substantially flat or decelerating, put
    # more mass on recent flatness; strong smoothness retains recent drift.
    vo=np.sqrt(.0001+np.mean(np.clip((np.diff(x))**2,0,.6)))
    slope_sig=sr*.6/np.sqrt(s)
    drift=(drift*np.clip((abs(drift)*s)/(slope_sig+.02),.2,1.))
    dr=drift
    if name=='level0': dr=0.
    if name=='level_quick':dr=.29*b1+.30*b2+.16*yd0+.153*b3
    if name=='level_flat':dr*=.22
    if name in ('level_pers','level_drift'):dr= .37*b2+.41*b3+.17*yd0+.05*b4
    if name=='level_flow':dr= .51*b2+.24*b3+.25*yd0
    if s<=4:
        dr=dr+(.38*b1 if vo<.06 and name not in ('level0','level_flat') else 0)
    dr=np.clip(dr,-.72/s,.78/s)
    # Mixture of forecasts anchored at a trimmed recent level and an
    # end-of-sample trend fit; discount extrapolating a slope when noisy.
    k=min(n,max(2,round(.54*s)))
    xnew=hubavg(x[-k:],np.exp2(t[-k:]/(s*.5)))
    mu=(.44*xnew+.26*a2+.17*a1+.13*a3)
    if name in ('level0','level_flat','level_pers'):
        xl=hubavg(x[-min(n,max(2,s//3)):],np.ones(min(n,max(2,s//3))))
        mu=.61*xnew+.24*xl+.08*a2+.07*a3
    if name=='level_drift':
        mu=.50*a2+.30*a3+.20*xnew
    if name=='level_flow':
        k=min(n,max(3,round(.75*s)))
        mu=hubavg(x[-k:]-dr*t[-k:],np.exp2(t[-k:]/(1.5*s)))
    if name=='level_pool':
        k=min(n,max(3,round(1.2*s)))
        mu=hubavg(x[-k:]-dr*t[-k:],np.exp2(t[-k:]/(2.*s)))
    xlast=hubavg(x[-min(n,3):],np.ones(min(n,3))) if s>4 else x[-1]
    alpha=(.19 if name not in ('level0','level_flat','level_pers') else .09)*np.exp2(-steps/(.3*s))
    if s<=4:
        alpha+=np.clip(.65-3.2*sc,.19,.60)*np.exp2(-steps/(1.3*s))
    hl=s*(1.12 if name not in ('level_drift','level_pers') else 2.4)
    bias=max(.49*sr**2,sig**2)* (1.3 if name=='level_flat' else .93)
    return mu*(1-alpha)+xlast*alpha+ dr*np.exp2(-np.arange(h)/hl).cumsum()+sea[phi]-bias

ADV_NAMES=['cond','cond0','condu','condf','condf2','condf3','condn','inter','interf','interstrong','level','level0','level_quick','level_flat','level_pers','level_flow','level_drift','level_pool','level_strong','level_new','iid','iidshort','iidtrim','iidseason','ar_fix','ar_long','ar_median']
def advanced(y,s,h,names=None):
    z,inv,pos=logscale(y)
    names=ADV_NAMES if names is None else names
    if len(z)<7:return {a:np.repeat(fill(y)[-1],h) for a in names}
    dec=decomp(z,s)
    ns=len(z);time=np.arange(-ns+1,1)
    retval={}
    for n in names:
        if n.startswith('cond'):
            lp=empirical(z,s,h,n,dec)
        elif n.startswith('iid'):
            sea,x,sm,rel,stren,sc=dec
            half=(.70 if n=='iidshort' else 1.75 if n!='iidtrim' else 2.35)*s
            w=np.exp2(time/half)
            tilt=1.0 if n not in ['iidtrim','iidshort'] else .55 if n=='iidtrim' else .90
            if n=='iidtrim' or n=='iidshort':
                tilt=np.clip(.38+1.9*sc,.48,.95)
            if n=='iidtrim':
                w[abs(x-np.median(x[-min(ns,6*s):]))>3.2*max(.08,sc)]*=.2
            x0=x if n=='iidseason' else z
            lp=np.repeat(wtmedian(x0,w*np.exp(-tilt*np.clip(x0-np.median(x0),-2.8,2.2))),h)
            if n=='iidseason':lp+=sea[np.arange(h)%s]
        elif n.startswith('ar_'):
            ss,x,sm,rel,stren,sc=dec
            k=min(ns,s*(9 if n=='ar_long' else 4))
            dwt=np.exp2(time[-k:]/(3.6*s if n=='ar_long' else 1.6*s))
            x1=x[-k:].copy()
            center=(hubavg(x1,dwt) if n!='ar_median' else wtmedian(x1,dwt*np.exp(-.75*np.clip(x1-np.mean(x1),-2.4,2.4))))
            x1-=center
            noise=max(.015,1.48*np.median(abs(x1)))
            cl=np.clip(x1,-3.*noise,3.*noise)
            b=arfit(cl,2 if n=='ar_long' else 1,dwt,.23)
            b=np.clip(b,-.5,.90)
            if sum(b)>1.:b*=.93/sum(b)
            xpast=list(cl[-len(b):])
            for j in range(h):
                xpast.append(np.dot(b,xpast[-len(b):][::-1]))
            lp=center+np.array(xpast[-h:])+ss[np.arange(h)%s]
            if n!='ar_median':lp-=min(.5,sc**2)*(.95 if n=='ar_fix' else 1.12)
        else:
            if n=='level_strong':
                ss,x,sm,rel,stren,sc=dec
                ss=ss/(.42+.58*rel if s>=8 else .12+.88*rel)
                dec0=(ss,z-ss[np.arange(-ns,0)%s],sm,rel,stren,sc)
            elif n=='level_new':
                dec0=decomp(z,s,1.25,4)
            else: dec0=dec
            lp=predictor(z,s,h,dec0,n)
        retval[n]=inv(lp)
    return retval
