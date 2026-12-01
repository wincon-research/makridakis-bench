import numpy as np
from functools import lru_cache
from scipy.linalg import cholesky, solve_triangular
from scipy.ndimage import median_filter
from scipy.special import ndtr
from adv import decomp
from stat_core import logscale

@lru_cache(128)
def setup(n,s,h):
    t=np.arange(n+h,dtype=float)
    ix=t/s
    lag=abs(ix[:,None]-ix[None,:])
    lagraw=abs(t[:,None]-t[None,:])
    aa=np.minimum(ix[:,None],ix[None,:])
    eye=np.eye(n+h)
    # Covariances scaled to have roughly unit marginal one-year increment variance.
    lin=np.outer(ix,ix)
    rw=aa.copy()
    # Increments follow stationary AR(1) with a one-year time scale.
    def iar(hl):
        rho=np.exp2(-1./(s*hl))
        delta=lagraw.copy()
        v0=lambda j: ((1+rho)/(1-rho)*j-2*rho*(1-rho**j)/(1-rho)**2)
        v=v0(t); l=v0(lagraw)
        return .5*(v[:,None]+v[None,:]-l)/v0(s)
    dr=iar(.44)
    dr2=iar(1.4)
    def matern(length):
        dist=np.sqrt(3)*lag/length
        k=(1+dist)*np.exp(-dist)
        return k/(2-2*(1+np.sqrt(3)/length)*np.exp(-np.sqrt(3)/length))
    m1,m2,m3=[matern(a) for a in [.63,1.6,3.6]]
    season0=(lagraw%s==0).astype(float)-1./s
    season1=season0*np.exp2(-lag/2.05)
    season2=season0*np.exp2(-lag/.75)
    shp=(np.cos(2*np.pi*lag)+.5*np.cos(4*np.pi*lag))/1.5
    # Differencing removes arbitrary absolute level from the likelihood.
    def pack(k):
        a=np.diff(np.diff(k[:n,:n],axis=0),axis=1)
        f=k[n:,:n]-k[n-1:n,:n]
        b=np.diff(f,axis=1)
        c=k[n:,n:].diagonal()+k[n-1,n-1]-2*k[n:,n-1]
        return np.ascontiguousarray(a),np.ascontiguousarray(b),np.ascontiguousarray(c)
    trend=[rw+.18*lin,m1+.13*lin,m2+.20*lin,
          m3+.26*lin+.055*rw,dr+.18*lin,dr2+.15*lin+.025*rw,
          .65*rw+.24*m2+.11*lin,
          .16*rw+.24*dr2+.12*lin,
          .18*rw+.55*m1+.11*lin]
    season=[.68*season0+.25*season1+.07*shp,
            .18*season0+.75*season2+.07*shp,
            .40*season0+.33*season1+.27*shp]
    obs=[eye,.53**lagraw,.88**lagraw]
    return [pack(k) for k in trend], [pack(k) for k in season], [pack(k) for k in obs]

GP_NAMES=['gp','gp_low','gp_no','gp_robust','gp_s','gp_alt','gp_long','gp_equal','gp_damp','gp_mix','gp_mixlow','gp_mixrob','gp_mixequal']
def gaussian(y,s,h,names=GP_NAMES):
    zz,inv,pos=logscale(y)
    z=zz[-min(len(zz),max(96,s*10)):]
    n=len(z)
    if n<max(8,s+3):return {a:np.repeat(y[-1],h) for a in names}
    sea,x,sm,rel,samp,sc=decomp(z,s)
    sea_amp=np.std(sea)
    # Physical covariance ranges driven by size of observed seasonal/remainder effects.
    dx=np.diff(x)
    sig2=max((1.4826*np.median(abs(dx-np.median(dx))))**2*.5, .30*np.var(dx),1.e-7)
    yoy=x[s:]-x[:-s]
    ya=max(abs(np.median(yoy)),(1.4826*np.median(abs(yoy-np.median(yoy))))*.65)
    trend_scale=np.clip(np.sqrt(max(.03,ya**2/sig2)),.07,12.)
    seas_scale=np.clip(max(.05,sea_amp/np.sqrt(sig2))*(1.1 if s>=8 else .85),.025,8)
    res=x-sm
    sig=max(.004,1.4826*np.median(abs(res-np.median(res))),.55*np.std(res))
    marginal=yoy-np.median(yoy)
    robust=np.clip(res,-3.55*sig,3.55*sig)-res
    zc=z+.86*robust
    a0=np.diff(zc)
    tr,sy,ob=setup(n,s,h)
    preds=[]; ll=[]; misc=[]
    # Gaussian-kernel empirical Bayes; balanced discrete prior on rates
    # avoids ML collapsing short histories into a single noisy regime.
    for it in range(len(tr)+1):
        if it==len(tr):tratio=0.
        for mt in ([.26,.80,2.1] if it!=len(tr) else [0.]):
            tratio=(trend_scale*mt)**2
            t0=tr[it%len(tr)]
            for sv,ms in ([(0,.54),(0,1.40),(1,1.13),(2,.90)] if seas_scale>.28 else [(0,.43),(1,1.40)]):
                sratio=(seas_scale*ms)**2
                for io in ([0,1,2] if it>=len(tr)-1 else [0,1]):
                    if io==2 and it!=len(tr):continue
                    if it==len(tr)-1 and io==0:continue
                    ss=sy[sv]
                    oo=ob[io]
                    k=oo[0]+tratio*t0[0]+sratio*ss[0]
                    try:
                        L=cholesky(k,lower=True,check_finite=False)
                    except np.linalg.LinAlgError:continue
                    white=solve_triangular(L,a0,lower=True,check_finite=False)
                    if np.any(~np.isfinite(white)):continue
                    # Recent-weighted marginal likelihood and weak regularization.
                    w=.63+.37*np.exp2(np.arange(-n+2,1)/(3.*s))
                    sq=(w*white)@white
                    scale=max(1e-8,(sq+1.6*sig2)/(w.sum()+1.6))
                    loglik=-.5*w.sum()*np.log(scale)-w@np.log(L.diagonal())
                    loglik-=(.22*abs(np.log(max(.3,mt))) if tratio else .48) +.36*(io==1)+.68*(io==2)+.17*(sv!=0)
                    f=oo[1]+tratio*t0[1]+sratio*ss[1]
                    p=oo[2]+tratio*t0[2]+sratio*ss[2]
                    l2=solve_triangular(L,f.T,lower=True,check_finite=False)
                    mu=zc[-1]+l2.T@white
                    var=np.clip((p-(l2*l2).sum(axis=0))*scale,1.e-9,.63)
                    mu=np.clip(mu,np.min(z[-min(n,s*2):])-1.0,np.max(z[-min(n,s*2):])+1.0)
                    preds.append((mu,var));ll.append(loglik);misc.append((it,mt,sv,ms,io))
    if not preds:return {a:np.repeat(y[-1],h) for a in names}
    ll=np.array(ll)
    th,nv=np.array(preds).transpose(1,0,2)
    misc=np.array(misc)
    normalizer=ll.max()
    level=np.median(x[-min(n,max(2,round(.40*s))):])
    out={}
    for name in names:
        tilt={
            'gp':.77,'gp_low':1.14,'gp_no':.17,'gp_robust':1.5,'gp_s':.83,'gp_long':.8,'gp_equal':.85,'gp_alt':.67,'gp_damp':.83,'gp_mix':.80,'gp_mixlow':1.14,'gp_mixrob':1.49,'gp_mixequal':.84
        }[name]
        l0=(ll-normalizer)*(1.0 if name not in ['gp_alt','gp_equal'] else .5 if name=='gp_alt' else .26)
        if name in ['gp_s','gp_mix','gp_mixlow']:l0+=.95*((misc[:,2]==1)|(misc[:,2]==2))
        if name=='gp_mixequal':l0*=.37
        if name=='gp_long':l0+=.90*((misc[:,0]==3)|(misc[:,0]==5)|(misc[:,0]==6))
        W=np.exp(l0); W/=W.sum()
        mu=W@th
        v=W@nv+W@((th-mu)**2)
        s2=(.70*v+.30*sig**2)*tilt if pos else 0.
        n1=mu-s2
        if name.startswith('gp_mix') and pos:
            # Exact tilted median of the empirical-Bayes Gaussian mixture.
            V=np.clip(.70*nv+.30*sig**2,.000005,.63)
            shifted=th-tilt*V
            ww=W[:,None]*np.exp(-tilt*(th-mu[None,:])+.5*tilt**2*V)
            ww/=ww.sum(axis=0,keepdims=True)
            S=np.sqrt(V)
            lo=(shifted-3*S).min(axis=0)
            hi=(shifted+3*S).max(axis=0)
            for _ in range(19):
                mid=(lo+hi)*.5
                ok=(ww*ndtr((mid[None,:]-shifted)/S)).sum(axis=0)>.5
                hi=np.where(ok,mid,hi);lo=np.where(ok,lo,mid)
            n1=(lo+hi)*.5
        if name=='gp_damp':
            stock=level+sea[np.arange(h)%s]
            d=n1-stock
            n1=stock+d*(.46+.5*np.exp2(-np.arange(h)/(s*.7)))
        out[name]=inv(n1)
    return out
