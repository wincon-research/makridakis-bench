import numpy as np, json, warnings
warnings.filterwarnings('ignore')

def load(path):
    return [json.loads(l) for l in open(path)]

def seas_test(y, m):
    n=len(y)
    if m<=1 or n<3*m: return False
    ym=y-y.mean()
    d=(ym**2).sum()
    if d<=0: return False
    ac=[ (ym[k:]*ym[:-k]).sum()/d for k in range(1,m+1)]
    lim=1.645*np.sqrt((1+2*np.sum(np.square(ac[:-1])))/n)
    return abs(ac[m-1])>lim

def decompose(y, m):
    # classical multiplicative decomposition -> seasonal indices
    n=len(y)
    if m%2==0:
        w=np.r_[0.5,np.ones(m-1),0.5]/m
    else:
        w=np.ones(m)/m
    trend=np.convolve(y,w,mode='valid')
    off=(len(w)-1)//2
    ratios=np.full(n,np.nan)
    ratios[off:off+len(trend)]=y[off:off+len(trend)]/trend
    si=np.array([np.nanmean(ratios[i::m]) for i in range(m)])
    si=si/si.mean()
    return si

def ses(y,h,alpha=None):
    best=None
    alphas=[alpha] if alpha else np.linspace(0.05,1,20)
    for a in alphas:
        l=y[0]; e=0
        for t in range(1,len(y)):
            e+=(y[t]-l)**2; l=a*y[t]+(1-a)*l
        if best is None or e<best[0]: best=(e,a,l)
    return np.full(h,best[2])

def theta_fc(y,h):
    n=len(y); t=np.arange(n)
    b,a=np.polyfit(t,y,1)
    f=ses(y,h)
    # SES alpha needed for theta drift correction; approximate standard: drift b/2
    # standard Theta: 0.5*LRL extrapolation + 0.5*SES on theta=2 line ~ SES(y)+b/2*(h steps + const)
    # use Hyndman's formulation
    alpha=_ses_alpha(y)
    hs=np.arange(1,h+1)
    return f + 0.5*b*(hs-1 + 1/alpha - ((1-alpha)**n)/alpha)

def _ses_alpha(y):
    best=None
    for a in np.linspace(0.05,1,20):
        l=y[0]; e=0
        for t in range(1,len(y)):
            e+=(y[t]-l)**2; l=a*y[t]+(1-a)*l
        if best is None or e<best[0]: best=(e,a)
    return best[1]
