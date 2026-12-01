import numpy as np
from numba import njit
@njit(cache=True)
def seasonal(y,s,local,mult):
    n=len(y);pat=np.zeros(s);power=0.
    if s==1 or n<2*s:return pat,power
    total=np.zeros(s);wt=np.zeros(s);v=0.;ws=0.;eps=np.abs(y).mean()*.02+1e-8
    cp=np.zeros(n+1)
    for i in range(n):cp[i+1]=cp[i]+y[i]
    for i in range(s//2,n-s//2):
        l=i-s//2;r=i+s//2
        m=(cp[r+1]-cp[l]-(.5*(y[l]+y[r]) if s%2==0 else 0.))/s
        val=y[i]-m
        if mult:val/=max(abs(m),eps)
        w=0.5**((n-i-1)/(s*local))
        total[i%s]+=val*w;wt[i%s]+=w;v+=val*val*w;ws+=w
    pat=total/np.maximum(wt,1e-8);pat-=pat.mean()
    sig=np.mean(pat*pat);noise=max(0,v/max(ws,1e-8)-sig)
    eff=min((n/s-1),local*2.4)
    shrink=max(0.,min(1.,1.-.9*noise/(eff*sig+1e-14)))
    if mult:pat=np.maximum(pat,-.85)
    return pat*shrink,sig/(sig+noise+1e-14)*shrink
@njit(cache=True)
def deseason(y,pat,mult):
    n=len(y);s=len(pat);z=np.empty(n)
    for i in range(n):
        z[i]=y[i]/(1+pat[i%s]) if mult else y[i]-pat[i%s]
    return z
@njit(cache=True)
def ols(y,k):
    n=len(y);k=min(k,n)
    if k<2:return 0.
    ym=y[-k:].mean();return np.sum((np.arange(k)-(k-1)/2)*(y[-k:]-ym))*12/(k*(k*k-1))
@njit(cache=True)
def core(y,h,s): # y already seasonally adjusted
    n=len(y);pred=np.zeros((5,h));k=min(n, max(3,h))
    slope=ols(y,n);sloc=ols(y,min(n,4*h));sshort=ols(y,min(n,h+2)); noise=np.mean(np.abs(np.diff(y)))+1e-8
    # fit exponential smoothing by one-step SSE
    best=1e100;lv=y[-1];a=1.
    for alpha in (.04,.10,.20,.35,.55,.78,.97):
        l=y[0];mse=0.
        for t in range(1,n):
            err=y[t]-l
            if t>=min(2,n-1):mse+=err*err
            l+=alpha*err
        if mse<best:a=alpha;lv=l;best=mse
    # fitted damped local trend, with initialization regularization and one step loss.
    dbest=1e100;dl=y[-1];db=0.;phi=.90
    for aa in (.15,.45,.78,.98):
        for bb in (.015,.08,.3,.7):
            for ph in (.86,.96,.995):
                b=ols(y[:min(6,n)],min(6,n));l=y[0];mse=0.
                for t in range(1,n):
                    err=y[t]-l-ph*b
                    if t>=min(3,n-1):mse+=err*err
                    b,l=ph*b+aa*bb*err,l+ph*b+aa*err
                penal=(1.+(bb+.2*aa)*1.8/n)*mse
                if penal<dbest:dbest=penal;dl=l;db=b;phi=ph
    # drift rate ensemble
    slopes=np.array([slope,sloc,sshort,ols(y,2*h),ols(y,8*h)])
    mid=np.median(slopes);avgsl=.25*slope+.5*mid+.25*sloc
    for j in range(h):
        t=j+1
        pred[0,j]=lv
        pred[1,j]=lv+.5*slope*(j+(1.-(1.-a)**n)/a)
        pred[2,j]=dl+db*phi*(1.-phi**t)/(1-phi)
        pred[3,j]=lv+avgsl*(j+(1-(1-a)**n)/a)*(.6+.4*.96**t)
        pred[4,j]=(.5*y[-1]+.5*lv)+(.5*mid+.5*sshort)*(.97*(1.-.97**t)/.03)
    return pred,np.array([a,slope,sloc,sshort,mid,db,phi,lv-y[-1],noise])
@njit(cache=True)
def stat_one(y,h,s):
    n=len(y);out=np.empty((13,h));mult=np.min(y)>0.
    # capped trailing sample for fast fitting; full history as long term covariates
    y=y[-max(240,s*30):];n=len(y)
    pat,signal=seasonal(y,s,16.,mult)
    z=deseason(y,pat,mult)
    cand,feat=core(z,h,s)
    pat2,sig2=seasonal(y,s,3.,mult)
    sd=1 if s>1 and s!=24 else (168 if s==24 else (52 if h==13 else (7 if h==14 else 1)))
    pat3,sig3=seasonal(z,sd,8.,mult)
    if s==24 and len(z)<3*168:sig3*=.5;pat3*=.5
    z2=deseason(z,pat3,mult)
    for j in range(h):
        # indices computed on capped segment
        k=(n+j)%s;ks=(n+j)%sd
        for i in range(5):out[i,j]=cand[i,j]*(1+pat[k]) if mult else cand[i,j]+pat[k]
        adj=(1+pat[k])/(1+pat[(n-1)%s]) if mult else 1.
        out[5,j]=y[-1]*adj if mult else y[-1]+pat[k]-pat[(n-1)%s]
        snew=(1+pat2[k])/(1+pat2[(n-1)%s]) if mult else 1.
        out[6,j]=y[-1]*snew if mult else y[-1]+pat2[k]-pat2[(n-1)%s]
        out[7,j]=y[n-s+(j%s)] if n>=s else y[-1]
        change=out[1,j]-out[0,j]
        weight=min(.9,.3+.6*sig3)
        multi=(z2[-1]*.5+np.mean(z2[-min(s,n):])*.5) if s>1 else z2[-1]
        out[8,j]=((multi*(1+pat3[ks]) if mult else multi+pat3[ks])*(1+pat[k]) if mult else multi+pat3[ks]+pat[k])+change*.4
        out[9,j]=(.25*out[0,j]+.35*out[1,j]+.25*out[2,j]+.15*out[3,j])
        out[10,j]=(.45*out[8,j]+.55*out[9,j])
        if n>=2*s:
            seasonal_level=(z[-min(3,n):].mean()+z[-s:].mean())*.5
            out[11,j]=seasonal_level*(1+pat2[k])+change*.6 if mult else seasonal_level+pat2[k]+change*.6
        else:out[11,j]=out[1,j]
        out[12,j]=y[-1]
    return out,np.concatenate((feat,np.array([signal,sig2,sig3])))
