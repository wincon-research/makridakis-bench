import json, numpy as np, numba as nb
from numba import njit, prange
GROUPS = {(6,1):'Y',(8,4):'Q',(18,12):'M',(13,1):'W',(14,1):'D',(48,24):'H'}
CATS = ['Macro','Micro','Demographic','Industry','Finance','Other']
def load(path):
    recs=[json.loads(l) for l in open(path+'/train.jsonl')]
    return recs
def gname(r): return GROUPS[(r['horizon'],r['season_length'])]

@njit(cache=True)
def _acf(y,k):
    n=len(y); m=y.mean(); d=0.0; s=0.0
    for i in range(n): d+=(y[i]-m)**2
    for i in range(n-k): s+=(y[i]-m)*(y[i+k]-m)
    return s/d if d>0 else 0.0

@njit(cache=True)
def seas_idx(y,m):
    n=len(y)
    if m<=1 or n<3*m: return np.ones(max(m,1))
    # acf test
    ss=0.0
    for i in range(1,m): ss+=_acf(y,i)**2
    lim=1.645*np.sqrt((1+2*ss)/n)
    if abs(_acf(y,m))<=lim: return np.ones(m)
    ma=np.full(n,np.nan)
    if m%2==0:
        for t in range(m//2,n-m//2):
            s=0.5*y[t-m//2]+0.5*y[t+m//2]
            for j in range(t-m//2+1,t+m//2): s+=y[j]
            ma[t]=s/m
    else:
        h=m//2
        for t in range(h,n-h):
            s=0.0
            for j in range(t-h,t+h+1): s+=y[j]
            ma[t]=s/m
    si=np.zeros(m); c=np.zeros(m)
    for t in range(n):
        if not np.isnan(ma[t]) and ma[t]>0:
            si[t%m]+=y[t]/ma[t]; c[t%m]+=1
    for i in range(m): si[i]=si[i]/c[i] if c[i]>0 else 1.0
    mu=si.mean()
    for i in range(m): si[i]/=mu
    return si

@njit(cache=True)
def ses_fit(y):
    n=len(y); best=1e300; ba=1.0; bl=y[n-1]
    for k in range(1,21):
        a=k*0.05
        l=y[0]; sse=0.0
        for t in range(1,n):
            e=y[t]-l; sse+=e*e; l=l+a*e
        if sse<best: best=sse; ba=a; bl=l
    return ba,bl

@njit(cache=True)
def holt_damped(y,H):
    # grid search over alpha,beta,phi; returns forecasts
    n=len(y); best=1e300; out=np.zeros(H)
    for ia in range(1,11):
        a=ia*0.1
        for ib in range(0,4):
            b=0.01+ib*0.1
            for ip in range(3):
                phi=0.8+0.09*ip if ip<2 else 0.98
                l=y[0]; bt=(y[1]-y[0]) if n>1 else 0.0; sse=0.0
                for t in range(1,n):
                    f=l+phi*bt; e=y[t]-f; sse+=e*e
                    ln=f+a*e; bt=phi*bt+a*b*e; l=ln
                    if sse>=best: break
                if sse<best:
                    best=sse; s=0.0; p=1.0
                    for h in range(H):
                        p*=phi; s+=p; out[h]=l+s*bt
    return out

@njit(cache=True)
def theta_fc(y,H):
    n=len(y); a,l=ses_fit(y)
    tm=(n-1)/2.0; ym=y.mean(); sxy=0.0; sxx=0.0
    for t in range(n):
        sxy+=(t-tm)*(y[t]-ym); sxx+=(t-tm)**2
    b=sxy/sxx if sxx>0 else 0.0
    out=np.zeros(H)
    for h in range(1,H+1):
        out[h-1]=l+0.5*b*((h-1)+1.0/a-((1-a)**n)/a)
    return out

@njit(parallel=True,cache=True)
def stat_all(flat,offs,Hs,ms,Hmax,cap):
    N=len(offs)-1
    out=np.zeros((N,4,Hmax))  # naive2, ses, theta, holtdamped (all on deseasonalized, reseasonalized)
    for i in prange(N):
        y=flat[offs[i]:offs[i+1]]
        if len(y)>cap: y=y[len(y)-cap:]
        H=Hs[i]; m=ms[i]; n=len(y)
        si=seas_idx(y,m)
        d=np.empty(n)
        for t in range(n): d[t]=y[t]/si[t%len(si)]
        a,l=ses_fit(d)
        th=theta_fc(d,H); hd=holt_damped(d,H)
        for h in range(H):
            s=si[(n+h)%len(si)]
            out[i,0,h]=d[n-1]*s; out[i,1,h]=l*s; out[i,2,h]=th[h]*s; out[i,3,h]=hd[h]*s
    return out

def pack(seqs):
    offs=np.zeros(len(seqs)+1,dtype=np.int64)
    offs[1:]=np.cumsum([len(s) for s in seqs])
    return np.concatenate(seqs).astype(np.float64),offs

def smape(y,p):
    d=np.abs(y)+np.abs(p)
    return np.where(d==0,0.0,200*np.abs(y-p)/np.where(d==0,1,d)).mean()
def mase_scale(y,m):
    m=max(m,1)
    return np.abs(y[m:]-y[:-m]).mean()
def metrics(trains,ms,ys,preds):
    """per-series smape, mase arrays"""
    sm=[];ma=[]
    for tr,m,y,p in zip(trains,ms,ys,preds):
        sm.append(smape(y,p)); ma.append(np.abs(y-p).mean()/mase_scale(tr,m))
    return np.array(sm),np.array(ma)
