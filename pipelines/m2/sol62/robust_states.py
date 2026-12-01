import numpy as np
from scipy.special import gammaln,ndtr
from scipy.ndimage import gaussian_filter1d
from numba import njit
from adv import decomp,wtmedian,robust_line
from stat_core import logscale

@njit(cache=True)
def fb(z,mu,sig,Q):
    n=len(z);k=len(mu)
    G=np.zeros((n,k))
    for i in range(n):
        for j in range(k):
            zz=(z[i]-mu[j])/sig[j]
            G[i,j]=max(1.e-19,np.exp(-.5*zz**2)/sig[j])
    a=np.zeros((n,k));b=np.ones((n,k))
    a[0]=G[0]/G[0].sum()
    for t in range(1,n):
        v=np.dot(a[t-1],Q)*G[t]
        a[t]=v/v.sum()
    for t in range(n-2,-1,-1):
        v=np.dot(Q,b[t+1]*G[t+1])
        b[t]=v/v.sum()
    state=a*b
    P=np.zeros((k,k))
    for i in range(n):
        state[i]/=state[i].sum()
        if i<n-1:
            v=a[i].reshape(-1,1)*(G[i+1]*b[i+1]).reshape(1,-1)*Q
            P+=v/max(1.e-20,v.sum())
    return state,P

def hmmp(z,s,h,k=3,mode=0):
    n=len(z)
    dt=decomp(z,s)
    sea,x,sm,rel,_,sc=dt
    if mode in [2,3]:
        half=(3.5 if s==12 else 9.5)*s
        cp=min(n,round(half))
        x=x[-cp:]
    else:
        cp=len(x)
    u=x-np.median(x)
    var=np.var(u)
    q=np.quantile(u,np.linspace(.165,.81,k))
    theta=q.copy()
    sigma=np.full(k,max(.005,np.std(u)*.64))
    Q=np.full((k,k),.39/(k-1))+.61*np.eye(k)
    Q/=Q.sum(axis=1,keepdims=True)
    wt=.5+.5*np.exp2(np.linspace(-1.5,0,cp))
    basevar=max(1e-5,var)
    for ep in range(28):
        w,c=fb(u,theta,sigma,Q)
        Q=c+.80+np.eye(k)*(1.6 if mode in [1,3] else .35)
        Q/=Q.sum(axis=1,keepdims=True)
        ww=w*wt[:,None]
        theta=(ww.T@u+.48*q)/(ww.sum(axis=0)+.48)
        m2=(ww*(u[:,None]-theta)**2).sum(axis=0)
        sigma=np.sqrt(np.maximum((m2+.58*basevar)/(ww.sum(axis=0)+2.1),.035*basevar))
    st,_=fb(u,theta,sigma,Q)
    last=st[-1]
    v2=np.minimum(sigma**2,1.25)
    t=np.arange(-cp,0)
    phasew=[]
    for j in range(s):
        wh=np.exp2((t+1)/(3.*s))*(t%s==j)
        if wh.sum()>0:
            p=(wh@st+1.9*st.mean(axis=0))/(wh.sum()+1.9)
        else:p=st.mean(axis=0)
        phasew.append(np.clip(p/np.maximum(.012,st.mean(axis=0)),.32,2.4))
    phasew=np.array(phasew)
    out=[]
    for j in range(h):
        last=last@Q
        pj=last*phasew[j%s]**(.65 if mode in [0,2] else .25)
        tilt=.94 if mode in [0,2] else 1.28
        p=tiltmed(theta,v2,pj,tilt)
        out.append(p+sea[j%s]+np.median(x))
    return np.array(out)

def tiltmed(mu,v,p,tilt=1.):
    a=mu-tilt*v
    var=np.maximum(.000002,v)
    b=np.exp(-tilt*mu+.5*tilt**2*var)*p
    b/=b.sum()
    low=np.min(a-3*np.sqrt(var)); high=np.max(a+3*np.sqrt(var))
    for _ in range(24):
        m=.5*(low+high)
        if b@ndtr((m-a)/np.sqrt(var)) >= .5:high=m
        else:low=m
    return .5*(low+high)

def cp(z,s,h,mode=0):
    n=len(z)
    sea,x,sm,rel,amp,sc=decomp(z,s)
    x=x[-min(n,132):]; n=len(x)
    mc=np.median(x)
    a=x-mc
    # Mid-range sample cleaning; do not mistake a large isolated observation
    # for a lasting shift in the location.
    e=a-gaussian_filter1d(a,sigma=max(1.0,s*.20),mode='nearest')
    sg=max(.009,1.4826*np.median(abs(e)),.55*np.std(e))
    x2=a+(.75 if mode!=2 else .42)*(np.clip(e,-2.6*sg,2.6*sg)-e)
    a0=2.1
    sv=max(.000025,sc**2,.28*np.var(x2))
    b0=sv*(a0-1.)
    minseg=max(3,round(s*.45))
    haz=1./((3.3 if mode in [0,2] else 1.95)*s)
    ll=[];P=[];V=[]
    for k in range(minseg,n+1):
        if n-k < minseg and k!=n:continue
        k0=.30
        end=x2[-k:]
        mean=end.mean();v0=np.var(end)
        a1=a0+k*.5
        b1=b0+.5*k*v0 + (mean**2)*k0*k/(2*(k0+k))
        vv=(b1/(a1-1))*(1+1/(k+k0))
        mu=mean*k/(k+k0)
        le=gammaln(a1)-gammaln(a0)+a0*np.log(b0)-a1*np.log(b1)+.5*np.log(k0/(k0+k))
        pen=(k-minseg)*np.log(1-haz)
        if k!=n:
            pre=x2[:-k]
            m=len(pre)
            a2=a0+.5*m
            b2=b0+.5*m*np.var(pre)+(pre.mean()**2)*k0*m/(2*(k0+m))
            le+=gammaln(a2)-gammaln(a0)+a0*np.log(b0)-a2*np.log(b2)+.5*np.log(k0/(k0+m))
            pen+=np.log(haz)
        ll.append(le+pen);P.append(mu);V.append(vv)
    ll=np.array(ll)
    pw=np.exp((ll-ll.max())*(.78 if mode in [0,3] else .94));pw/=pw.sum()
    P=np.array(P);V=np.array(V)
    # Account for rare downside realizations as the horizon grows; old
    # observations supply a conservative unconditional distribution.
    ww=np.exp2(np.arange(-n+1,1)/max(s*2.4,3))
    pp0=wtmedian(a,ww)
    oldsig=max(sv, min(.8,np.average((x2-pp0)**2,weights=ww)))
    P=np.r_[P, pp0]
    V=np.clip(np.r_[V, oldsig],.000005,1.1)
    p=[]
    for j in range(h):
        w0=1.-np.exp(-(j+1)*haz*(.62 if mode!=3 else .89))
        theta=np.r_[(1.-w0)*pw,w0]
        mu=tiltmed(P,V,theta,.95 if mode in [0,1] else 1.32 if mode==2 else .7)
        p.append(mu+mc+sea[j%s])
    return np.array(p)

ROB_NAMES=['hmm2','hmm3','hmmlocal','hmmwide','cp','cp_fast','cp_robust','cp_low','rob_median','rob_recent','rob_shrink','rob_merge','rob_tilt']
def models(y,s,h,names=ROB_NAMES):
    z,inv,pos=logscale(y)
    o={}
    ss,x,sm,rel,amp,sc=decomp(z,s)
    time=np.arange(-len(x)+1,1)
    for n in names:
        if n.startswith('hmm'):
            pr=hmmp(z,s,h,2 if n=='hmm2' else 3,{'hmm2':0,'hmm3':1,'hmmlocal':2,'hmmwide':3}[n])
        elif n.startswith('cp'):
            pr=cp(z,s,h,{'cp':0,'cp_fast':1,'cp_robust':2,'cp_low':3}[n])
        else:
            # Conditional weighted empirical uncertainty with a regime prior
            # favoring recent stable data when old spikes are transitory.
            resid=x-np.median(x)
            nr=min(len(x),max(4,s))
            sig1=max(.027,1.4826*np.median(abs(x[-nr:]-np.median(x[-nr:]))))
            sig2=max(.027,1.4826*np.median(abs(x-np.median(x))))
            decay=1.35 if n=='rob_median' else .58 if n=='rob_recent' else 1.75
            tilt=.75 if n=='rob_shrink' else 1.27 if n=='rob_tilt' else 1.03
            a=.58 if n=='rob_merge' else .38
            w0=np.exp2(time/(s*decay))
            uncond=wtmedian(x,w0*np.exp(-tilt*np.minimum(2.5,resid)))
            b=wtmedian(x[-nr:],np.exp2(time[-nr:]/(s*.44))*np.exp(-tilt*np.minimum(2.5,resid[-nr:])))
            lu=0. if n in ('rob_median','rob_recent') else np.clip(1-sig1/sig2,.04,.75)*a
            pr=(1-lu)*uncond+lu*b+ss[np.arange(h)%s]
            for j in range(h):
                q=(time-1)%s==j%s
                if q.sum()>2:
                    ww=w0*(1.+rel*2.5*q)
                    phase=wtmedian(x,ww*np.exp(-tilt*np.minimum(2.5,resid)))
                    pr[j]+=(phase-uncond)*.53
        o[n]=inv(pr)
    return o

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    from collections import defaultdict
    from harness import *
    def work(case):
        k,r,y,t=case
        return k,models(y,r['s'],r['horizon'])
    _,rs=load()
    d=defaultdict(dict)
    with ProcessPoolExecutor(2) as pool:
        for k,v in pool.map(work,iterrows(rs),chunksize=12):
            for n,p in v.items():d[n][k]=p
    export('cv_rob.pkl',dict(d));bench(rs,d,print_detail=True)
