import numpy as np
from scipy.ndimage import uniform_filter1d
import torch
from torch import nn

def comp(y,h=18,m=12):
    n=len(y);t=np.arange(n);u=np.arange(n,n+h);ix=t%m;jx=u%m
    # log-scale; stabilized by a small scale-relative offset
    shift=min(0.,min(y))-max(np.mean(abs(y))*.0001,.000001)
    z=np.log(np.maximum(1e-8,y-shift))
    ma=uniform_filter1d(z,min(n,m+1),mode='reflect')
    rr=z-ma
    # winsorization/de-seasoning, iteratively refine seasonal estimate
    def pp(v,ix):
        return np.bincount(ix,weights=v,minlength=m)/np.maximum(1,np.bincount(ix,minlength=m))
    def prof(v,ix):
        p=pp(v,ix);p-=p.mean()
        err=v-p[ix]
        r=np.median(abs(err-np.median(err)))*1.48+np.std(err)*.15+.001
        return pp(p[ix]+np.clip(err,-2.4*r,2.4*r),ix),r
    p,rn=prof(rr,ix)
    for _ in range(2):
        stre=max(.01,np.mean((p-p.mean())**2)/rn**2)
        shrink=np.clip(1-1/max(.01,stre*max(n/m-1,.5)),0,1)
        p-=p.mean()
        ad=z-shrink*p[ix]
        lev=uniform_filter1d(ma+np.clip(ad-ma,-2.8*rn,2.8*rn),min(m+1,n),mode='reflect')
        rr=z-lev;p,rn=prof(rr,ix);ma=lev
    p-=p.mean()
    # lower order harmonic shrinkage
    sp=np.fft.rfft(p);sp[min(3,len(sp)):]=0
    lp=np.fft.irfft(sp,n=m)
    p3,r3=prof(rr[-m*3:],ix[-m*3:]);p3-=p3.mean()
    p2,r2=prof(rr[-m*2:],ix[-m*2:]);p2-=p2.mean()
    sl=np.array([np.mean(rr[ix==k][-1:]) if np.any(ix==k) else 0. for k in range(m)])
    sl-=sl.mean()
    pmed=np.array([np.median(rr[ix==k]) if np.any(ix==k) else 0. for k in range(m)]);pmed-=pmed.mean()
    # use full seasonal estimate for level if history long or seasonality strong
    sh=shrink
    adj=z-sh*p[ix];mid=np.median(adj[-m:])
    eps=np.mean(abs(np.diff(adj)))*.88+rn*.15+.006
    def ls(k):
        kk=min(n,k); xx=(t[-kk:]-(n-1))/m;sd=np.std(xx)
        yy=adj[-kk:]; sl=np.cov(xx,yy)[0,1]/(sd**2+1e-8) if kk>2 else 0.
        return np.mean(yy)-sl*xx.mean(),sl
    L=[];D=[];S=[]
    for k in [1,3,6,12,24,48,96]:
        L.append(.70*np.mean(adj[-k:])+.30*np.median(adj[-k:]))
    for k in [8,16,32,60]:
        lv,slp=ls(k);L.append(lv)
    # damped slopes on a variety of windows, zero component available
    D=[0.]
    for k in [8,16,24,48,120]:
        lv,slp=ls(k);D.append(np.clip(slp,-.45,.45))
    if n>=m*2: ann=np.mean(adj[-m:])-np.mean(adj[-2*m:-m])
    else: ann=ls(2*m)[1]
    D.append(np.clip(ann,-.45,.45))
    S=[np.zeros(h),p[jx],lp[jx],p3[jx],p2[jx],sl[jx],pmed[jx],p[jx]*sh]
    L=(np.array(L)-mid)/eps; D=np.array(D)/eps;S=np.stack(S,-1)/eps
    # empirical predictors of smoothing scale
    adjdiff=np.diff(adj); el=adj-ma
    f=[n/80,np.log(eps),np.log(rn),np.std(z)/eps,np.std(adj)/eps,sh,np.std(p)/eps,np.std(lp)/eps,np.std(p-sl)/eps,np.std(p-p3)/eps]
    t0=adj-adj.mean()
    for v in [rr,el,t0]:
        for k in [1,2,3,m]:
            f.append(np.sum(v[k:]*v[:-k])/(np.sum(v*v)+1e-9)*n/max(1,n-k))
    f+=list(L);f+=list(D)
    return [np.array(f,'f').clip(-10,10),L.astype('f').clip(-16,16),D.astype('f').clip(-10,10),S.astype('f').clip(-24,24),mid,eps,shift]

def locfeatures(y,h,m,minlen=15,step=1):
    # cumulative past loss of level/seasonality/trend candidates, evaluated only on observations available at each origin
    states=[];n=len(y);ts=list(range(min(minlen,n),n+1,step))
    if ts[-1]!=n:ts.append(n)
    for t in ts: states.append(comp(y[:t],h,m))
    nL,nD,nS=len(states[0][1]),len(states[0][2]),states[0][3].shape[-1];K=nL+nD+nS
    # chronological accumulation of relative absolute loss, winsorized to reduce outlier influence
    loss=np.zeros((n+1,K));cnt=np.zeros(n+1); dh=np.cumsum(.95**np.arange(h))/m
    for j,(t,st) in enumerate(zip(ts,states)):
        F,L,D,S,mid,e,shift=st
        length=min(n-t,h)
        if length:
            seas=.5*S[:length,-1]+.5*S[:length,1]
            lev=.25*L[1]+.35*L[2]+.25*L[3]+.15*L[8]
            tr=.2*D[4]*dh[:length]
            obs=(np.log((y[t:t+length]-shift).clip(1e-8))-mid)/e
            lp=L[None,:]+(tr+seas-obs)[:,None]
            dp=D[None,:]*dh[:length,None]+(lev+seas-obs)[:,None]
            sp=S[:length,:]+(lev+tr-obs)[:,None]
            aa=np.concatenate([np.abs(lp)-np.mean(abs(lp),axis=1,keepdims=True),np.abs(dp)-np.mean(abs(dp),axis=1,keepdims=True),np.abs(sp)-np.mean(abs(sp),axis=1,keepdims=True)],axis=1)
            loss[t+1:t+1+length]+=aa.clip(-3,3)
            cnt[t+1:t+1+length]+=1
    # equal weight per outcome month, discount distant windows
    risk=np.cumsum(loss/np.maximum(cnt[:,None],1),axis=0)
    nt=np.cumsum(cnt>0)
    for j,(t,st) in enumerate(zip(ts,states)):
        a=max(0,t-72);raw=(risk[t]-risk[a])/(nt[t]-nt[a]+8)
        st[0]=np.r_[st[0],raw.astype('f')]
    return ts,states
class Mixer(nn.Module):
    def __init__(self,d,k=(11,7,8),width=32):
        super().__init__();self.k=k
        self.f=nn.Sequential(nn.Linear(d,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.1),nn.Linear(width,sum(k)))
        self.linear=nn.Linear(d,sum(k))
        nn.init.zeros_(self.linear.weight);nn.init.zeros_(self.linear.bias)
        nn.init.zeros_(self.f[-1].weight);nn.init.zeros_(self.f[-1].bias)
        self.register_buffer('prior',torch.tensor([0.,0.,0.,0.,-.5,-1.,-2.,-1.5,-1.,-1.,-2.,1.,-2.,-1.,-.6,-.5,-.5,-.8,-.2,0.,-.8,-1.,-1.5,-2.,-.8,1.]))
    def forward(self,F,L,D,S,dh):
        raw=self.f(F)+self.linear(F)+self.prior
        # a weak local risk adjustment learned from repeated past forecasts
        raw=raw-F[:,-sum(self.k):]*3
        wL,wD,wS=[w.softmax(-1) for w in torch.split(raw,self.k,-1)]
        return (wL*L).sum(-1)[:,None]+(wD*D).sum(-1)[:,None]*dh+(wS[:,None,:]*S).sum(-1)
