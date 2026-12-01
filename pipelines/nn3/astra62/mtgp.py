import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse.linalg import LinearOperator,cg
from scipy.ndimage import uniform_filter1d
from smooth import transf,invert
from dyn import cpred
def vmat(z,axis=0):
    z=z-z.mean(0);return z.T@z/max(1,len(z)-1)
def rg(A,shrink,floor=.01):
    return (1-shrink)*A+shrink*np.diag(np.diag(A))+np.eye(len(A))*floor
def mt_one(Y,h=18,m=12,shrink=.45,trend=1.,rob=True,meanrev=.45):
    n,d=Y.shape;t=np.arange(n+h,dtype=float);diff=abs(t[:,None]-t);per=(diff%m==0)*1.
    # Components are in units of overall observation variability
    mu=Y.mean(0);Z=Y-mu;sc=np.std(Z,axis=0)+1e-7;Z=Z/sc
    # Initialize variance components from frequency-separated residuals
    def ma(v,k):return uniform_filter1d(v,min(k,len(v)),axis=0,mode='reflect')
    ix=(t[:n]%m).astype(int);M=np.eye(m)[ix]
    prof=np.linalg.solve(M.T@M+np.eye(m)*.15,M.T@(Z-ma(Z,m+1)))
    a=Z-prof[ix];lv=ma(a,m+1);e0=a-lv
    if rob:
        sd=1.4826*np.median(abs(e0-np.median(e0,axis=0)),0)+.15*np.std(e0,axis=0)+.05
        e=e0.clip(-3*sd,3*sd)
    else:e=e0
    N=rg(vmat(e)*min(1.7,n/max(1,n-m-3)),shrink*.65,.015)
    # white measurement residuals can themselves be strongly correlated across panel members
    S0=vmat(prof)
    # debias annual amplitude estimate for finite years, with diagonal regularization
    def debias(A,c,flo=.025):
        mult=np.sqrt(np.maximum(flo,1-c*np.diag(N)/(np.diag(A)+1e-6)))
        return A*mult[None,:]*mult[:,None]
    S=rg(debias(S0,1/max(1,n/m-1)),shrink,.012)
    if n>m:
        L0=vmat(lv[m:]-lv[:-m])*1.35
    else:L0=vmat(lv)*.7
    L0=debias(L0,1.25/m,.045)
    # Include cross-series covariance for medium term levels and sustained changes
    L=rg(L0,shrink+.12*(1-shrink),.012)*trend
    A=rg(debias(vmat(lv),1/m),shrink,.025)
    # short-lag autocorrelation can be positive or negative
    ac=np.diag((e[1:].T@e[:-1])/max(1,n-1))/(np.diag(vmat(e))+.001)
    pos=ac.clip(0,.8); CN=rg(N,shrink)*np.sqrt(pos[:,None]*pos[None,:])/.65
    neg=(-ac).clip(0,.52); CM=rg(N,shrink)*np.sqrt(neg[:,None]*neg[None,:])/.65
    N=N-CN*.28-CM*.28
    vv=lambda tt: tt+4*np.expm1(-tt/4)
    w=.36
    Kl=(w*np.minimum.outer(t,t)+(1-w)*.5*(vv(t)[:,None]+vv(t)[None,:]-vv(diff)))/m
    # variance allocated to both mean-reverting transient and integrated levels
    Klong=(1.+diff/8.)*np.exp(-diff/8.)
    Kseas=per*(.80+.20*np.exp(-diff/36.))
    Kseas+=.18*np.cos(diff*2*np.pi/m)
    Kn=.6**diff;Km=(-.58)**diff
    Kt=np.outer(t/n,t/n)
    Ks=[Kl,Klong,Kseas,Kn,Km,Kt,np.ones((n+h,n+h))]
    Cs=[L*(1-meanrev),A*meanrev,S,CN,CM,A*.65,np.eye(d)*10.]
    def pred(zz):
        F=[cho_factor(np.eye(n)*N[j,j]+sum(C[j,j]*K[:n,:n] for K,C in zip(Ks,Cs)),lower=True,check_finite=False) for j in range(d)]
        trks=[np.ascontiguousarray(K[:n,:n]) for K in Ks]
        def op(v):
            x=v.reshape(n,d);res=x@N
            for K,C in zip(trks,Cs):res+=K@(x@C)
            return res.ravel()
        def pre(v):
            x=v.reshape(n,d);return np.stack([cho_solve(F[j],x[:,j],check_finite=False) for j in range(d)],1).ravel()
        op1=LinearOperator((n*d,n*d),matvec=op,dtype='d');pre1=LinearOperator(op1.shape,matvec=pre,dtype='d')
        alpha,info=cg(op1,zz.ravel(),M=pre1,rtol=5e-5,maxiter=220)
        alpha=alpha.reshape(n,d)
        return sum(K[n:,:n]@(alpha@C) for K,C in zip(Ks,Cs))
    ZZ=Z.copy()
    if rob: ZZ-=e0-e
    return mu+pred(ZZ)*sc
def groups(lens,m,group=True):
    sizes=sorted(set(lens));gr=[]
    while sizes:
        n=sizes[0]
        ns=[i for i in sizes if i<=n+min(m,round(n*.16))] if group else [n]
        sizes=[i for i in sizes if i not in ns];gr.append(np.where(np.isin(lens,ns))[0])
    return gr
def mtgp(ys,h=18,m=12,power=.5,shrink=.5,group=True,trend=.75,rob=True,meanrev=.45):
    lens=np.array(list(map(len,ys)));out=[None]*len(ys)
    for ids in groups(lens,m,group):
        n=min(lens[ids]);zs=[transf(ys[i],power) for i in ids];Z=np.stack([v[0][-n:] for v in zs],1)
        res=mt_one(Z,h,m,shrink,trend,rob,meanrev)
        for ix,i in enumerate(ids):
            out[i]=invert(res[:,ix],zs[ix][1],zs[ix][2],power)
    return np.stack(out)
