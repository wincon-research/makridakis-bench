import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.special import softmax,logsumexp
from scipy.stats import qmc
def kernels_bma(n,h,m,pars):
    t=np.arange(n+h,dtype=float);k=t[:,None]-t;d=abs(k);mm=d%m;c=np.cos(2*np.pi*d/m);br=np.minimum.outer(t,t)
    z=t/n;sl=np.outer(z,z)
    for p in pars:
        # Variance ratios relative to observation noise, spanning stationary, integrated and temporally smooth dynamics
        dep=10**(-2+3.9*p[0]);rng=2.+52*p[1]**1.7
        a=d/rng*1.732
        K=dep*(1+a)*np.exp(-a)
        v1=10**(-4.3+5.2*p[2]);tau=.2+15*p[3]**2
        # integrated Ornstein Uhlenbeck local trend with persistence tau
        v=lambda x: x+tau*np.expm1(-x/tau)
        K+=v1*.5*(v(t)[:,None]+v(t)[None,:]-v(d))
        K+=10**(-3+3.2*p[4])*br+10**(-2.4+3.9*p[5])*sl
        # annual effect with smoothness and time variation
        seas=10**(-2.5+4.75*p[6]);smooth=10**(-1.6+3.3*p[7])
        ratio=p[8];ks=np.exp(-(1-c)/smooth)*ratio+(mm==0)*(1-ratio)
        dy=p[9]**1.5;K+=seas*ks*(1-dy+dy*np.exp(-d/(12*10**(-.2+1.6*p[10]))))
        # short-lived signed AR processes and persistent high-frequency oscillations
        ar=-.68+1.61*p[11]; K+=10**(-1.7+2.8*p[12])*(ar**d)
        # small harmonic at approximate trading-week / quarter duration; low prior on large amplitude
        K+=10**(-3+3.25*p[13])*np.exp(-d/(3+37*p[14]))*np.cos(d*2*np.pi/(2.8+.3*p[15]))
        K.flat[::len(t)+1]+=1.
        yield K
def bmadata(Y,h=18,m=12,kpow=9,validation=True):
    n,D=Y.shape
    shift=np.minimum(0.,np.min(Y,axis=0))-np.maximum(1e-7,np.mean(abs(Y),axis=0)*.0002)
    pos=Y-shift
    sc=np.exp(np.log(pos).mean(0));raw=pos/sc;logz=np.log(raw)
    pows=np.array([0.,.5,1.])
    Z=np.stack([logz]+[(raw**p-1)/p for p in pows[1:]],axis=-1)
    ZZ=Z.reshape(n,-1); outp=[];mls=[];cvs=[]
    # Low-discrepancy prior quadrature, fixed across origins
    pars=qmc.Sobol(d=16,scramble=True,seed=115).random_base2(kpow)
    UU=np.column_stack([ZZ,np.ones(n)])
    # Use genuine historical conditional forecasts to tune horizon performance
    if validation:
        cuts=[c for c in [n-h,n-2*h,n-3*h] if c>=max(14,int(.32*n))]
        if len(cuts)==0 and n>=18:cuts=[max(13,n-7)]
    else:cuts=[]
    for K in kernels_bma(n,h,m,pars):
        L=cholesky(K[:n,:n],lower=True,check_finite=False)
        V=solve_triangular(L,UU,lower=True,check_finite=False)
        rez=[]
        for c in [n]+cuts:
            T=V[:c];V1=T[:,-1];VZ=T[:,:-1]
            ss=V1@V1;b=(V1@VZ)/ss
            err=VZ-V1[:,None]*b
            v2=np.maximum(1e-12,np.sum(err**2,axis=0)/(c-1))
            alpha=solve_triangular(L[:c,:c].T,err,lower=False,check_finite=False)
            H=h if c==n else min(h,n-c)
            mu=(K[c:c+H,:c]@alpha+b[None,:]).reshape(H,D,len(pows))
            val=inverse(mu,sc,shift,pows)
            if c==n:
                nll=np.sum(np.log(np.diag(L)))+.5*(np.log(ss)+(n-1)*np.log(v2))
                outp.append(val);mls.append(-nll.reshape(D,len(pows)))
            else:
                yy=Y[c:c+H,:,None];loss=np.mean(2*np.abs(val-yy)/(np.abs(val)+np.abs(yy)+1e-8),0)
                rez.append(loss)
        cvs.append(np.mean(rez,0) if rez else np.zeros((D,len(pows))))
    return np.stack(outp),np.stack(mls),np.stack(cvs)
def inverse(mu,sc,shift,pows):
    yhat=np.stack([np.exp(mu[:,:,i].clip(-8,5)) if p==0 else np.maximum(1e-6,1+mu[:,:,i]*p)**(1./p) for i,p in enumerate(pows)],axis=-1)
    return shift[None,:,None]+sc[None,:,None]*yhat
def combine_bma(data,like=.4,cv=1.,eb=0.):
    pp,ml,er=data; K,H,D,P=pp.shape
    nn=ml-ml.max((0,2),keepdims=True)
    # normalize CV loss by difficulty level; 2-4 correlated holdouts are not independent months
    risk=er/(np.mean(er,axis=(0,2),keepdims=True)+.01)
    logits=like*nn-cv*4*np.log(risk+.22)
    pi=softmax(logits,axis=(0,2))
    if eb and D>2:
        pr=(1-eb)/(K*P)+eb*pi.mean(1,keepdims=True)
        pi=softmax(logits+.65*np.log(pr),axis=(0,2))
    return np.sum(pi[:,None,:,:]*pp,axis=(0,3)).T
def bmapred(ys,h=18,m=12,kpow=9,configs=((.4,1.,.2),)):
    lens=np.array(list(map(len,ys)));out=np.zeros((len(configs),len(ys),h))
    for n in np.unique(lens):
        ids=np.where(lens==n)[0];Y=np.stack([ys[i] for i in ids],1)
        data=bmadata(Y,h,m,kpow,validation=any(c[1] for c in configs))
        for i,cf in enumerate(configs):
            out[i,ids]=combine_bma(data,*cf)
    return out
