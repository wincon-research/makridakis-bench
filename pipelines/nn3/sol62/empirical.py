import numpy as np
from scipy.ndimage import gaussian_filter1d
from statfast import safe_ac

def smooth_median(x,w,sd,lam,degree=0.):
    # Integrate the training empirical residual distribution under the target loss.
    med=np.median(x)
    x0=np.clip(med,-1.5*sd,1.5*sd)
    d=np.linspace(x0-sd,x0+sd,35)
    a=(x[:,None]-d[None,:])
    er=2*np.tanh(np.sqrt(a*a+(.08*sd+.006)**2)/2)
    e=w@er / max(w.sum(),1e-10) + lam*np.sqrt(d*d+(.25*sd)**2)
    j=np.argmin(e)
    return d[j]

def bias_one(x,p,m,c):
    x=np.asarray(x)
    if len(x)<max(12,m+1) or np.min(x)<=0 or np.min(p)<=0:return np.zeros_like(p)
    z=np.log(x)
    f=np.log(p)
    n=len(z); h=len(f); k=n//m
    s=np.std(z[-min(n,36):])
    if s<.005:return np.zeros_like(f)
    w0=c.get('w',.5); half=c.get('half',30)
    rr=c.get('risk',.13); eps=c.get('alpha',.35); typ=c.get('type',0)
    sx=(np.arange(n)[:,None]-n)%m==np.arange(m)[None,:]
    pp=(np.arange(h)[:,None]%m)==np.arange(m)[None,:]
    wo=np.exp((np.arange(n)-n)/half)
    by=f-f.mean()
    mbase=by@pp/np.maximum(pp.sum(0),1)
    mbase-=mbase.mean()
    a=z-(sx@mbase)
    initial=gaussian_filter1d(a,3.5,mode='nearest')
    v=a-initial
    sv=np.maximum(np.std(v),.003)
    y1=np.clip(v,-2.5*sv,2.5*sv)+initial
    az=a-np.average(a,weights=wo)
    autoc=0.6*safe_ac(az,1)+.4*safe_ac(az,2)
    stri=np.clip((autoc-.10)/.55,0,1)
    lv=gaussian_filter1d(y1,3.0 if typ==1 else 5,mode='nearest')
    if typ==1: 
        W=np.exp(-.5*((np.arange(n)[:,None]-np.arange(n)[None,:])/4)**2)*(np.abs(np.arange(n)[:,None]-np.arange(n)[None,:])>0)
        lv=W@y1/W.sum(1)
    a0=np.average(a,weights=wo)
    if typ==2: 
        lvl=.2*np.quantile(a,.50)+.8*a0
        lv=np.repeat(lvl,n)
    else:
        lv=stri*lv+(1-stri)*a0
    res=a-lv
    sg=np.sqrt(np.average(res**2,weights=wo))
    dd=smooth_median(res,wo,max(.01,sg),rr)
    if c.get('based',0):
        # Re-center empirical location against current statistical level.
        f1=(f - (pp@mbase))
        base=.55*a0+.45*lv[-1]
        dd=dd+.65*(base-f1.mean())*(1-stri*.65)
    if c.get('phase',0) and k>=3:
        q=np.array([smooth_median(res,wo*(1+3*sx[:,j]),max(.01,sg),rr) for j in range(m)])
        dd=(1-eps)*dd+eps*(pp@q)
    amp=np.clip((s-.035)/.20,0,1)
    if c.get('vol',1)==0:amp=1.
    if c.get('vol',1)==2:amp=np.minimum((s/.35)**2,1)
    damp=np.clip(1.0-.6*stri,.25,1)
    return amp*w0*damp*np.clip(dd,-.45*s,.45*s)*np.ones_like(f)
