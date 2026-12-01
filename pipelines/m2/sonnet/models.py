import numpy as np, warnings
warnings.filterwarnings('ignore')
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

def snaive(y,h,m):
    y=np.asarray(y); return np.array([y[len(y)-m+(i%m)] for i in range(h)])
def snaive_mean(y,h,m,k=2):
    y=np.asarray(y); k=min(k,len(y)//m)
    # avg of last k years scaled to last-year level
    out=[]
    for i in range(h):
        vals=[y[len(y)-m*j+(i%m)] for j in range(1,k+1)]
        out.append(np.mean(vals))
    return np.array(out)
def naive(y,h,m): return np.repeat(y[-1],h)
def drift_sn(y,h,m):
    # seasonal naive with yoy growth of last year applied
    y=np.asarray(y)
    if len(y)<2*m: return snaive(y,h,m)
    g=np.sum(y[-m:])/max(np.sum(y[-2*m:-m]),1e-9); g=np.clip(g,0.7,1.4)
    return snaive(y,h,m)*g
def hw(y,h,m,trend='add',damped=True,seasonal='mul',log=False):
    y=np.asarray(y,float)
    try:
        yy=np.log(y) if log else y
        s=seasonal if len(y)>=2*m+2 and m>1 else None
        if s=='mul' and (log or y.min()<=0): s='add' if not log else 'add'
        mod=ExponentialSmoothing(yy,trend=trend,damped_trend=damped if trend else False,seasonal=s,seasonal_periods=m if s else None,initialization_method='estimated').fit()
        f=mod.forecast(h)
        f=np.exp(f) if log else f
        if not np.all(np.isfinite(f)): raise ValueError
        return f
    except Exception:
        return snaive(y,h,m) if len(y)>=m else naive(y,h,m)
def theta(y,h,m):
    y=np.asarray(y,float); n=len(y)
    if m>1 and n>=2*m and y.min()>0:
        # classical multiplicative decomposition
        from statsmodels.tsa.seasonal import seasonal_decompose
        d=seasonal_decompose(y,model='multiplicative',period=m,two_sided=True)
        si=np.array([np.nanmean(d.seasonal[i::m]) for i in range(m)]); si=si/si.mean()
        sa=y/si[np.arange(n)%m]
        fs=np.array([si[(n+i)%m] for i in range(h)])
    else:
        sa=y; fs=np.ones(h)
    t=np.arange(n); b,a=np.polyfit(t,sa,1)
    # SES
    alpha=0.3
    best=None
    for al in np.linspace(0.05,1,20):
        l=sa[0]; e=0
        for v in sa[1:]:
            e+=(v-l)**2; l=al*v+(1-al)*l
        if best is None or e<best[0]: best=(e,al,l)
    _,al,l=best
    hh=np.arange(1,h+1)
    f=l+0.5*b*(hh-1+1/al-((1-al)**n)/al)
    return f*fs
def ets_auto(y,h,m):
    y=np.asarray(y,float)
    cands=[]
    for tr in (None,'add'):
        for dp in ([False] if tr is None else [True]):
            for se in ('add','mul'):
                if se=='mul' and y.min()<=0: continue
                if len(y)<2*m+2: se=None
                try:
                    mod=ExponentialSmoothing(y,trend=tr,damped_trend=dp,seasonal=se,seasonal_periods=m if se else None,initialization_method='estimated').fit()
                    n=len(y);k=mod.params.get('smoothing_level') is not None
                    cands.append((mod.aicc,mod.forecast(h)))
                except Exception: pass
    cands=[c for c in cands if np.isfinite(c[0]) and np.all(np.isfinite(c[1]))]
    if not cands: return snaive(y,h,m)
    return min(cands,key=lambda c:c[0])[1]
