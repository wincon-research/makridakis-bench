import numpy as np
from collections import defaultdict

def fgroups(hist):
    lens=np.array([len(x) for x in hist]); ll=np.sort(lens)
    if len(ll)<12: return np.zeros(len(hist),dtype=int)
    poss=np.arange(1,len(ll)); score=np.diff(ll).astype(float)
    score[(poss<max(6,len(ll)*.14))|(poss>min(len(ll)-6,len(ll)*.86))]=0
    k=score.argmax()
    if score[k]<15: return np.zeros(len(hist),dtype=int)
    return (lens>ll[k]).astype(int)

def ac(z,k=1):
    if len(z)<=k+2:return 0.
    a,b=z[k:],z[:-k]; a=a-a.mean();b=b-b.mean()
    return a@b/max(np.linalg.norm(a)*np.linalg.norm(b),1e-10)

def ss(z): return max(np.std(z),.002)
def taper(x,k):
    x=x[-k:]; return np.mean(x)

def transforms(x):
    sc=max(np.median(np.abs(x[-36:])),1e-9)
    p=bool(np.min(x)>0)
    z=np.log(np.maximum(x/sc,1e-6)) if p else np.arcsinh(x/sc)
    return z,sc,p

def make_priors(hist,groups,ms,maxoff=150,minhist=14):
    out={}
    logh=[transforms(x)[0] for x in hist]
    lens=np.array([len(x) for x in hist])
    for off in range(maxoff+1):
      for g in np.unique(groups):
       for m in sorted(set(ms)):
        if m<=1: continue
        ix=np.flatnonzero((groups==g)&(lens-off>=max(2*m,minhist))&(ms==m))
        if len(ix)<5:continue
        # retain end-aligned profiles; keep shared long-horizon level independent from cross-series data
        allv=[]
        for i in ix:
            z=logh[i][:lens[i]-off]
            a=z[-min(len(z)//m,5)*m:].reshape(-1,m)
            a=a-a.mean(axis=-1,keepdims=True)
            sd=ss(a)
            allv.append(np.mean(a/sd,axis=0))
        A=np.array(allv)
        out[off,g,m]=(np.median(A,axis=0),A,ix)
    return out

def gen(x,m,h,prior=None,group=0,ix=None):
    z,sc,pos=transforms(x)
    n=len(z); m=max(m,1)
    L=np.arange(h)
    sd=ss(z[-3*m:])
    za=z[-m:]; level=np.mean(za); delta=0
    ints=np.arange(n)
    phases=(ints-n)%m
    centered=z-level
    cnt=np.bincount(phases,minlength=m)
    ols=np.bincount(phases,weights=centered,minlength=m)/np.maximum(cnt,1)
    zyr=z[-(min(6,n//m)*m):].reshape(-1,m) if n>=m else np.pad(z,(m-n,0),constant_values=level).reshape(1,m)
    k=len(zyr); ly=zyr.mean(axis=1); zy=zyr-ly[:,None]
    wy=.76**np.arange(k-1,-1,-1)
    act=np.average(zy,axis=0,weights=wy)
    un=np.average(zy,axis=0)
    mv=zy.var(axis=0) if k>1 else np.full(m,sd**2)
    no=np.mean(mv)*k/max(1,k-1)
    noise=np.sqrt(max(.065*sd**2,no,.002**2))
    strength=max(0,np.mean(un**2)-no/max(k,1)); corr=strength/max(1e-8,noise**2)
    rep=zy[-1]-act
    if k>1: delta=ly[-1]-ly[-2]
    py=np.zeros(m); similar=np.zeros(m)
    if prior is not None:
        py,A,I=prior
        coeff=A@act/np.maximum(np.linalg.norm(A,axis=1)*np.linalg.norm(act),1e-10)
        weight=np.exp(6*(coeff-1))
        if ix is not None: weight[I==ix]=0
        similar=np.sum(A*weight[:,None],axis=0)/max(weight.sum(),1e-6)
    frac=np.clip((corr+.025)/(corr+.7/max(k,1)),0,1.)
    sk=frac*act+(1-frac)*sd*(.27*py+.30*similar)
    sk=sk-sk.mean()
    rs=z-sk[phases]
    # Event-level forecasts and summary features, in standardized log units
    r0=rs[-1]
    dx=np.diff(rs); dscale=ss(dx[-2*m:]); ar1=ac(rs[-4*m:])
    tendency=(taper(rs,4)-taper(rs,m))
    lev=.4*taper(rs,m)+.40*taper(rs,max(m//3,1))+.20*taper(rs,max(m//2,1))
    lev += np.clip(ar1-.45,0,.45)*.6*(r0-taper(rs,4)) 
    off=lev
    fscale=max(sd,.035)
    phase=L % m
    step=L+1
    phasefeat=np.stack([sk[phase], act[phase], un[phase], ols[phase], rep[phase], noise*py[phase],noise*similar[phase],
                       zy[-1,phase], zy[max(k-2,0),phase], zy[max(k-3,0),phase],
                       np.sqrt(mv[phase]),act[(phase-1)%m],act[(phase+1)%m], np.min(zy[:,phase],axis=0), np.max(zy[:,phase],axis=0)],axis=1)/fscale
    x1=np.array([0.0 if group==0 else 1.,min(n,110)/100,k/6,np.log(sd),np.log(noise),np.log(dscale),
                 corr,frac,delta/fscale,(lev-level)/fscale, (r0-level)/fscale,
                 (taper(rs,3)-lev)/fscale,(taper(rs,6)-lev)/fscale,(taper(rs,m)-lev)/fscale,
                 (taper(rs,2*m)-lev)/fscale,(taper(rs,3*m)-lev)/fscale,(z.mean()-lev)/fscale,
                 (np.median(rs[-2*m:])-lev)/fscale,(np.median(z[-m:])-lev)/fscale,
                 np.max(np.abs(z[-3*m:]-lev))/fscale,np.mean(np.abs(dx[-m:]))/fscale,
                 safe_prod(np.diff(ly))])
    x2=np.array([ac(z,k) for k in (1,2,3,4,6,m,m+1,2*m)] + [ac(rs[-4*m:],k) for k in (1,2,3,m)] + [ac(dx,k) for k in (1,2,m)])
    base=off+sk[phase]
    exptrend=(.8*(taper(rs,4)-taper(rs,12))+.35*delta)*(1-np.exp(-step/8))
    local=(r0-off)*np.clip(ar1,0,.96)**step
    seas=np.column_stack([step/m,(step>m)*1.,base-off,exptrend,local,np.sin(phase*2*np.pi/m),np.cos(phase*2*np.pi/m)])
    seas[:,2:5]/=fscale
    X=np.column_stack([seas,phasefeat,np.tile(np.r_[x1,x2],(h,1))])
    # Neural sequence: beginning of each row aligned with next month (year-periodic representation).
    yy=np.zeros((4,m)); yy[-min(k,4):]=(zyr[-4:]-off)/fscale
    fill=np.zeros_like(yy); fill[-min(k,4):]=1
    yy=np.stack([yy,fill],axis=0)
    return np.clip(X,-20,20).astype('f'),base,fscale,sc,pos,yy.astype('f'),off

def safe_prod(dx):
    return (dx[-1]*np.sign(dx[-2]))/max(ss(dx),.03) if len(dx)>1 else 0.

def examples(hist,ms,hs,groups=None,train=True,maxoff=None,priors=None,grid=1,minhist=17):
    nv=len(hist); ms=np.asarray(ms)
    if groups is None: groups=fgroups(hist)
    if maxoff is None: maxoff=max(map(len,hist))-minhist if train else 0
    if priors is None: priors=make_priors(hist,groups,ms,maxoff)
    for i,x0 in enumerate(hist):
        n=len(x0); m=ms[i]; H=hs[i]
        offs=range(1,min(n-minhist,maxoff)+1,grid) if train else (0,)
        for b in offs:
            x=x0[:n-b]; h=min(b,H) if train else H
            yy=np.asarray(x0[n-b:n-b+h]) if train else None
            feats=gen(x,m,h,priors.get((b,groups[i],m)),groups[i],i)
            yield i,b,h,feats,yy
