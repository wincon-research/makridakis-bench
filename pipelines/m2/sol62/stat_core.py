import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import minimize
from scipy.stats import norm

def fill(y):
    y=np.asarray(y,dtype=float)
    v=np.flatnonzero(np.isfinite(y))
    return np.interp(np.arange(len(y)),v,y[v]) if len(v) else np.zeros_like(y)

def slope(z,w=None):
    t=np.arange(len(z),dtype=float)
    if w is None:
        t-=t.mean()
        return (z@t)/(t@t+1.e-9)
    t-=np.sum(w*t)/w.sum()
    return (z@(w*t))/(t@(w*t)+1.e-9)

def hubavg(z,w):
    a=np.median(z); sig=np.median(np.abs(z-a))*1.4826+.012
    return a+np.average(np.clip(z-a,-2.1*sig,2.1*sig),weights=w)

def logscale(y):
    y=fill(y)
    pos=np.all(y>0)
    scale=max(1.e-8,np.median(abs(y)))
    return np.log(y) if pos else np.arcsinh(y/scale), np.exp if pos else lambda x:scale*np.sinh(x),pos

def seasonal(z,s,periods=5, decay=2.8, lean=3, pivot=1, no_season=False):
    n=len(z)
    if no_season or n<1.5*s: return np.zeros(s),z.copy(),0.
    # Estimate growth first via differences between equal phases; remove a smooth
    # low-frequency curve, then estimate phase conditional on the de-trended values.
    k=min(n-s,int(periods*s))
    yoy=z[-k:]-z[-k-s:-s]
    d=hubavg(yoy,np.exp2((np.arange(k)-k+1)/(decay*s)))/s
    t=np.arange(n)
    zz=z-d*(t-n+1)
    def avg_season(r):
        k=min(n,int(periods*s))
        phase=(np.arange(-k,0) % s)
        a=np.zeros(s)
        for j in range(s):
            z_j=r[-k:][phase==j]
            if len(z_j):
                w=np.exp2((np.flatnonzero(phase==j)-k+1)/(s*decay))
                a[j]=hubavg(z_j,w) if len(z_j)>2 else np.average(z_j,weights=w)
        return a-a.mean()
    se=avg_season(zz)
    for _ in range(pivot):
        # Trim extreme disturbances before removing moving average local level.
        a=zz-se[(t-n)%s]
        med=median_filter(a,size=(s//2*2+1),mode='nearest')
        diff=a-med; noise=(1.4826*np.median(abs(diff))+1e-6)
        a=med+np.clip(diff,-2.8*noise,2.8*noise)
        smooth=np.convolve(np.pad(a,(s//2,s//2),mode='edge'),np.r_[.5,np.ones(s-1),.5]/s,'valid')
        se=avg_season(zz-smooth)
    res=(z-se[(t-n)%s])
    v2=np.median(np.abs(np.diff(res,n=1)-np.median(np.diff(res,n=1))))**2/.455 if n>3 else .01
    v2=max(v2, .3*np.var(np.diff(res)),.00002)
    # Positive part James-Stein-style shrinkage by seasonal measurement error.
    reliab=np.clip(1-lean*v2/max(1,n/s)/max(1e-7,np.var(se)),0,1)
    sh=.25+.75*reliab if s==12 else .08+.92*reliab
    se*=sh
    return se,z-se[(t-n)%s],reliab

def localfit(z,s,h,mode='blend', seas=None, shrink=1., bias=0.):
    n=len(z)
    if seas is None:
        seas, x, reliab=seasonal(z,s)
    else: x=z-seas[np.arange(-n,0)%s]
    time=np.arange(1,h+1)
    # Avoid fitting noisy month-to-month variation as growth.
    win=lambda k:min(n,max(2,round(s*k)))
    ww=win(3)
    yoy=x[s:]-x[:-s]
    dx=np.diff(x)
    sig=max(.005,1.048*np.median(np.abs(dx-np.median(dx))), .32*np.std(dx))
    def center(k):
        k=win(k)
        return hubavg(x[-k:],np.exp2(np.linspace(-.6,0,k)))
    def reg(k):
        k=win(k)
        a=x[-k:].copy()
        d=slope(a)
        z=a-d*np.arange(-k+1,1)
        rr=z-np.median(z)
        sigloc=max(.012,1.4826*np.median(abs(rr)),.4*sig)
        a=a-np.sign(rr)*np.maximum(abs(rr)-2.4*sigloc,0.)
        d=slope(a,np.exp2(np.linspace(-.85,0,k)))
        endpoint=np.average(a-d*np.arange(-k+1,1),weights=np.exp2(np.linspace(-.85,0,k)))
        return d,endpoint
    dlong,e1=reg(3.5)
    dmed,e2=reg(1.65)
    dshort,e3=reg(.85)
    if len(yoy):
        dy=hubavg(yoy[-s:],np.ones(min(s,len(yoy))))/s
        dy2=hubavg(yoy[-min(len(yoy),3*s):],np.exp2(np.linspace(-1.2,0,min(len(yoy),3*s))))/s
    else:
        dy=dy2=dmed
    d=.3*dlong+.26*dmed+.14*dshort+.3*dy
    d2=.5*dlong+.5*dy2
    e=center(.8)+d*(win(.8)-1)*.43
    level3=center(.33)
    level6=center(.58)
    if mode=='flat':
        e=.7*level6+.3*e;e0=e;d=0
    elif mode=='fast':
        d=.45*dmed+.3*dshort+.25*dy
        e=.43*e2+.35*level3+.22*e3;e0=e
    elif mode=='slow':
        d=d2
        e=.40*e1+.25*e2+.35*(center(1)+d*(win(1)-1)*.48);e0=e
    elif mode=='undamped':
        d=.55*d2+.45*d
        e=.33*e2+.33*e+.34*(level6+d*win(.58)*.45);e0=e
    elif mode=='rw':
        d=d*.5
        e=.6*x[-1]+.4*level3;e0=e
    elif mode=='quarter':
        d=.45*dmed+.20*dshort+.15*dy+.2*dlong
        dr=np.mean(np.diff(x[-win(2.5):]))
        recent_noise=np.std(np.diff(x[-win(2.5):]))+.0001
        persistence=abs(dr)/(recent_noise+.0001)
        recw=np.clip(.75-.2*persistence,.25,.73)
        e=recw*x[-1]+(1-recw)*(.5*e2+.5*e3)
        e0=e
    else:
        recent=(.50*level6+.50*level3)+d*win(.43)*.45
        diff=recent-e
        # Faster level adaptation when shift is credible, without extrapolating the shift.
        rw=.50+.38*np.clip(abs(diff)/(1.15*sig)-.30,0,1)
        e=(1-rw)*e+rw*recent
        e=.85*e+.15*(.58*e2+.42*e3)
        if n>=2*s:
            pre=x[-min(n,3*s):-s//2]
            post=x[-s//2:]
            errpre=pre - dlong*np.arange(-len(pre)-len(post)+1,-len(post)+1)
            sigpre=max(.014,1.4826*np.median(np.abs(errpre-np.median(errpre))))
            cl=post-dlong*np.arange(-len(post)+1,1)
            sep=abs(np.median(cl)-np.median(errpre))
            if sep>3*sigpre and np.std(post)<sep*.46:
                dw=.5*np.clip((sep/sigpre-3)/3,0,1)
                e=(1-dw)*e+dw*np.mean(post)
                d*=1-dw*.7
        e0=e
    # A relatively high speed limit protects numerically unstable short histories.
    d=np.clip(d,-1./s,1./s)*shrink
    hl={'slow':1.65,'fast':.78,'flat':1.,'rw':.8,'undamped':9e4,'quarter':2.5}.get(mode,1.3)*s
    discount=np.exp2(-np.arange(h)/hl).cumsum()
    # Lognormal tilted median correction: robust irregular-component variance.
    smooth=median_filter(x,size=min(n//2*2-1,s//2*2+1),mode='nearest') if n>=5 else x
    res=x-smooth
    sc2=max((1.4826*np.median(abs(res-np.median(res))))**2,.45*np.var(res),.17*sig**2)
    sc2=min(.46,sc2)
    pred=e0+d*discount+seas[np.arange(h)%s]-bias*sc2
    return pred, (seas,x,d,sc2,sig,e0)

def statistics(y,s,h,names=None):
    z,inv,pos=logscale(y)
    names=FAST_NAMES if names is None else names
    if len(z)<7: return {x:np.repeat(fill(y)[-1],h) for x in names}
    if not pos:
        return {x:inv(localfit(z,s,h,mode='flat')[0]) for x in names}
    n=len(z)
    seas,des,reliab=seasonal(z,s)
    out={}
    for name in names:
        label=name
        if name=='baseline':
            from baseline import baseline
            out[name]=baseline(y,s,h)
            continue
        if name=='last':
            out[name]=np.repeat(y[-1],h);continue
        if name=='snaive':
            out[name]=np.resize(y[-s:],h);continue
        if name=='lastn':
            k=min(n,max(2,round(.45*s)))
            out[name]=np.exp(np.repeat(hubavg(z[-k:],np.ones(k)),h));continue
        mode=name
        if mode.startswith('seasonal_'):
            mode='blend'
        if name=='year':
            # More responsive, same-season projection built from recent rolling levels.
            p,(_,x,d,v,sig,e)=localfit(z,s,h,'blend',seas,bias=0)
            dz=x[s:]-x[:-s]
            d0=(.6*np.median(dz[-s:])+.4*np.median(dz))/s if len(dz) else d
            d0=np.clip(d0,-.9/s,.9/s)
            ns=min(n//s,4)*s
            if ns:
                t=np.arange(-ns+1,1)
                a=(z[-ns:]-d0*t).reshape(-1,s)
                ph=np.average(a,axis=0,weights=np.exp2(np.arange(len(a))/1.6))
                pred=.62*(e+d*np.arange(1,h+1)*.7+seas[np.arange(h)%s])+.38*(np.resize(ph,h)+d0*np.arange(1,h+1)*.78)-.85*v
            else:pred=p-.8*v
        else:
            se=seas
            sf=1.
            if name=='seasonal_new': se=seasonal(z,s,3,1.0,1.7)[0]
            if name=='seasonal_old': se=seasonal(z,s,12,5.,2.0)[0]
            if name=='seasonal_free': se=seasonal(z,s,6,2.6,0.)[0]
            if name=='seasonal_zero':se=np.zeros(s)
            if name=='safety':mode='blend';sf=.62
            if name=='nobias':mode='blend'
            if name=='strongbias':mode='blend'
            pred=localfit(z,s,h,mode, se,shrink=sf,bias=0. if name=='nobias' else 2.0 if name=='strongbias' else .95)[0]
        out[label]=inv(pred)
    return out

FAST_NAMES=['baseline','last','lastn','snaive','blend','fast','flat','slow','year','undamped','rw','quarter','safety','nobias','strongbias','seasonal_new','seasonal_old','seasonal_free','seasonal_zero']

def external(y,s,h,names):
    from statsforecast import models as sf
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    z,inv,pos=logscale(y)
    choices={
      'autoets':lambda:sf.AutoETS(season_length=s),
      'dampedets':lambda:sf.AutoETS(season_length=s,model='AZZ',damped=True),
      'autotheta':lambda:sf.AutoTheta(season_length=s,decomposition_type='additive'),
      'autoces':lambda:sf.AutoCES(season_length=s),
      'autoarima':lambda:sf.AutoARIMA(season_length=s,max_p=3,max_q=3,max_P=1,max_Q=1,nmodels=22, approximation=len(y)>100),
      'arima_noseas':lambda:sf.AutoARIMA(season_length=1,max_p=3,max_q=3,nmodels=18),
      'mstl':lambda:sf.MSTL(season_length=s,trend_forecaster=sf.AutoETS(model='ZZN')),
    }
    result={}
    v=localfit(z,s,h)[1][3] if len(z)>=7 else 0.
    for name in names:
        try:
            if name=='hw':
                model=ExponentialSmoothing(z,trend='add',damped_trend=True,seasonal='add' if len(z)>=2*s else None,seasonal_periods=s)
                pred=model.fit(optimized=True).forecast(h)
            else:
                pred=choices[name]().forecast(z,h)['mean']
            p=inv(np.clip(pred,z[-min(len(z),2*s):].min()-1.5,z[-min(len(z),2*s):].max()+1.4)-(.85*v if pos else 0.))
            if not np.all(np.isfinite(p)):raise ValueError()
            result[name]=p
        except Exception:
            result[name]=statistics(y,s,h,['blend'])['blend']
    return result
