import numpy as np
from scipy.linalg import solve
from scipy.ndimage import median_filter

def sanitize(x):
    x=np.asarray(x,dtype='d')
    sc=max(np.median(np.abs(x)),1e-10)
    return x/sc,sc

def safe_ac(x,k):
    if len(x)<k+3: return 0.
    a=x[k:]; b=x[:-k]
    a=a-np.mean(a); b=b-np.mean(b)
    return float(a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-8))

def annual_prior(hist,m,transform=.0):
    # all phase axes anchored at sample cutoff
    arr=[]
    for x in hist:
        x,s=sanitize(x)
        if len(x)<m*2 or np.any(x<=0): continue
        z=np.log(x) if transform==0 else np.expm1(transform*np.log(x))/transform
        a=z[-min(len(z)//m,6)*m:].reshape(-1,m)
        a=a-a.mean(1,keepdims=True)
        a=a/np.maximum(np.std(a),1e-5)
        arr.append(a)
    if len(arr)<5:
        return np.zeros(m),np.eye(m)
    M=np.stack([a.mean(0) for a in arr])
    v=np.median(M,axis=0); v-=v.mean()
    # Estimate covariance of repeatable components, not in-year noise.
    cs=[]
    for a in arr:
        k=len(a); v1=a.mean(0)-v
        cs.append(np.outer(v1,v1)-((a-a.mean(0)).T@(a-a.mean(0)))/(k*(k-1)))
    cov=np.mean(cs,axis=0)
    d,U=np.linalg.eigh(cov)
    cov=(U*np.maximum(d,0))@U.T
    return v,cov

def fitridge(x,h,m,prior=None,trans=0,half=48,cs=1.5,lev=7,tr=.25,ar=.5,rob=.0,season_decay=0.,detail=False):
    x,s=sanitize(x)
    n=len(x)
    if np.min(x)<=0: return np.repeat(np.median(x[-m:])*s,h)
    y=np.log(x) if trans==0 else np.expm1(trans*np.log(x))/trans
    inds=np.arange(n)
    t=inds-(n-1)
    D=(np.arange(n+h)[:,None]-n)%m==np.arange(m)[None,:]
    d=D[:n].astype(float)-1/m
    w=2**(t/max(half,1)); w/=w.mean()
    # Initial estimate with moderate seasonal regularization and a stiffer level smoother
    z=y[-min(n//m,5)*m:].reshape(-1,m) if n>=m else np.zeros((1,m))
    z=z-z.mean(1,keepdims=True)
    wa=2**(m*np.arange(-len(z)+1,1)/max(half,1))
    avg=np.average(z,axis=0,weights=wa)
    err=z-avg
    noise=np.sum(wa[:,None]*err**2)/(max(wa.sum()-1,1)*m)
    sig=max(np.std(y[-min(n,3*m):]),1e-5)
    sigma=np.sqrt(max(noise,sig**2*.10,1e-9))
    if prior is None: pp=np.zeros(m); cov=np.eye(m)*.1
    else: pp,cov=prior
    if n>=2*m: 
        # Pairwise covariation between matched months of different years.
        strength=np.average(avg**2)-noise/max((wa.sum()**2/(wa@wa)),1.)
    else: strength=0.
    rel=np.clip(strength/(.001+noise),0,100)
    sp=cs/max(.07,rel) 
    P=sp*np.linalg.inv(np.eye(m)*.65+cov*1.6)
    pp=pp*sig if prior is not None else pp
    pscale=np.dot(pp,avg)/max(pp@pp,1e-8)
    pp=pp*np.clip(.60+.45*pscale,0,2.)
    # Local levels as random walks, with optional regularized global drift.
    R=(np.arange(n)[:,None]>=np.arange(1,n)[None,:]).astype(float)
    X=np.column_stack([np.ones(n),t/m,R,d])
    k=X.shape[1]
    PEN=np.zeros((k,k))
    PEN[1,1]=max(n/m,1)*max(3,1/(tr**2+1e-8))
    PEN[2:n+1,2:n+1]=np.eye(n-1)*lev
    PEN[-m:,-m:]=P
    B=0*X[0]; B[-m:]=P@pp
    def fit(w):
        return solve((X.T*w)@X+PEN,(X.T*w)@y+B,assume_a='pos',check_finite=False)
    b=fit(w)
    res=y-X@b
    if rob: 
        noise2=max(np.median(np.abs(res))*1.4826,sigma*.45)
        w2=w/np.maximum(1,np.abs(res)/(rob*noise2))
        b=fit(w2); res=y-X@b
    hz=np.arange(1,h+1)
    seas=(D[n:].astype(float)-1/m)@b[-m:]
    f=b[0]+np.sum(b[2:n+1])+(tr>0)*b[1]*(1-np.exp(-hz/(1.15*m)))*1.15
    ac=np.clip(safe_ac(res,1)*1.3,-.63,.90)
    if n>=2*m and season_decay>0: 
        ds=z[-1]-avg
        b12=np.clip(np.mean((z[1:]-avg)*(z[:-1]-avg))/max(noise,1e-8),0,.78)
        seas=seas+b12*season_decay*ds[(hz-1)%m]
    p=f+seas+ar*ac**hz*res[-1]
    if detail: return p,(X@b,b[-m:],sigma,rel)
    if trans==0: p=np.exp(np.clip(p,-12,12))
    else: p=np.maximum(1+trans*p,1e-5)**(1/trans)
    return np.clip(p*s,np.min(x)*s*.4,np.max(x)*s*2.5)
