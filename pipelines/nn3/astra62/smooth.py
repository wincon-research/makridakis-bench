import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.linalg import solve
def trendfit(z,m=12,rob=2.5):
    n=len(z)
    # centered moving averages, extend endpoints via reflected data
    smooth=uniform_filter1d(z,m+1,mode='reflect')
    detr=z-smooth
    t=np.arange(n)%m
    seas=np.array([np.mean(detr[t==j]) if np.any(t==j) else 0. for j in range(m)])
    for it in range(3):
        err=detr-seas[t]
        sigma=np.median(abs(err-np.median(err)))*1.4826+.04*np.std(z)+1e-6
        ww=np.minimum(1.,rob*sigma/(abs(err)+1e-9))
        seas=np.bincount(t,weights=ww*detr,minlength=m)/np.maximum(.01,np.bincount(t,weights=ww,minlength=m))
        seas-=seas.mean()
        strength=np.mean(seas**2)/(sigma**2+1e-10)
        shrink=np.clip(1.-1/(max(.5,(n/m)-1.)*max(.0001,strength)),0,1)
        seas*=shrink
        a=z-seas[t]
        smooth=uniform_filter1d(smooth+(a-smooth).clip(-rob*sigma,rob*sigma),m+1,mode='reflect')
        detr=z-smooth
    return smooth,seas,sigma,shrink
def robustreg(X,y,base,reg,cut=1.8):
    w=base.copy()
    for _ in range(5):
        b=np.linalg.solve((X.T*w)@X+np.diag(reg),(X.T*w)@y)
        err=y-X@b
        sig=(np.median(abs(err-np.median(err)))*1.4826+np.std(err)*.12+1e-8)
        w=base/np.maximum(1.,abs(err)/(sig*cut))
    return b
def local(z,h=18,m=12,spec='balanced',rob=1.8):
    # z is already normalized & transformed input (can be signed)
    n=len(z);t=np.arange(n);f=np.arange(n,n+h)
    if n<5: return np.full(h,np.median(z))
    tr,seas,sg,shrink=trendfit(z,m,rob)
    adj=z-seas[t%m]
    # autocorrelation of non-seasonal and nontrend residual (lag 1) and low-frequency signal strength
    r=adj-tr
    total=np.mean((adj-np.median(adj))**2)+1e-9
    nois=np.mean(abs(np.diff(adj))).clip(1e-8)*.886
    rough=np.sqrt((np.mean(np.diff(tr)**2)+1e-10)/(nois**2+1e-10))
    # trend-noise ratio: a large ratio implies persistence and shorter smoothing window
    ac=np.clip(1-np.mean(np.diff(adj)**2)/2/total,0,1)
    # profile from all data; also recent years to capture non-stationarity
    if n>=4*m:
        ss=trendfit(z[-(3*m):],m,rob)[1];inds=(f-(n-3*m))%m
        s=.75*seas[f%m]+.25*ss[inds]
    else: s=seas[f%m]
    if spec.startswith('f'): hl=2+7*(1-ac)**2;tshrink=.7
    elif spec.startswith('s'): hl=8+7*(1-ac);tshrink=.4
    elif spec.startswith('n'): hl=3+10*(1-ac);tshrink=0.
    elif spec.startswith('l'): hl=3+12*(1-ac);tshrink=1.
    else: hl=3.5+9*(1-ac)**1.5;tshrink=.55
    # latest level and slope estimated by discounted data & weak slope prior
    x=(t-n+1)/m
    scal=np.std(adj)+1e-7
    X=np.stack([np.ones(n),x],1);w=2.**((t-n+1)/hl)
    b=robustreg(X,adj,w,np.array([1e-7,(nois/scal)**2*9+.4]),rob)
    d=np.clip(b[1],-scal,scal)
    # shrink the fitted trend according to its sign stability with longer trajectory
    nr=min(n,m*4);b2=robustreg(X[-nr:],adj[-nr:],np.ones(nr),[1e-7,1.],rob)
    ds=tshrink*(.65*d+.35*b2[1])*(.55+.45*(b2[1]*d>0))
    # high-persistence, low-noise series require faster current level estimation
    now=b[0]
    rho=(np.sum(r[:-1]*r[1:])/(np.sum(r[:-1]**2)+1e-8)).clip(0,.85)
    # short equilibrium correction
    eadj=np.median(adj[-min(3,n):])-b[0]
    delta=eadj*(rho**np.arange(1,h+1))
    return now+s+ds*np.cumsum(.95**np.arange(h))/m+delta
def transf(y,power):
    scale=np.mean(abs(y))+1e-8; mn=min(y.min()/scale,0)
    z=np.maximum(.0001,y/scale-mn)
    z=np.log(z) if power==0 else (z**power-1)/power
    return z,scale,mn
def invert(p,scale,mn,power):
    return scale*(mn+(np.exp(np.clip(p,-11,5)) if power==0 else (1+power*p).clip(.00001)**(1/power)))
def smooth(y,h=18,m=12,power=.5,spec='b',rob=1.8):
    z,scale,mn=transf(y,power)
    return invert(local(z,h,m,spec,rob),scale,mn,power)
