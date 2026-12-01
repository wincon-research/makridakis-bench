import numpy as np
from smooth import transf,invert,trendfit,local
def wmed(v,w,q=.5):
 ix=np.argsort(v);v=v[ix];ww=w[ix];cw=(np.cumsum(ww)-.5*ww)/max(1e-9,ww.sum())
 return np.interp(q,cw,v)
def robustloc(v,w,loss):
 w=w/(w.sum()+1e-10);md=wmed(v,w);s=wmed(abs(v-md),w)*1.48+.001
 if loss=='m':return .8*md+.2*np.sum(w*np.clip(v,md-2*s,md+2*s))
 if loss=='h':
    for _ in range(3):
        ww=w/np.maximum(1,abs(v-md)/(s*.75+1e-7));md=v@ww/ww.sum()
    return md
 if loss=='s':
    md+=0.
    for _ in range(5):
        # smoothed local estimating equation for tanh-shaped sMAPE on log scale
        ww=w/np.cosh(np.clip((v-md)/2,-10,10))**2
        md=.4*md+.6*wmed(v,ww)
    return md
 return np.sum(w*v)
def analog(y,h=18,m=12,power=0,method='knn',loss='h'):
    z,sc,shift=transf(y,power);n=len(z)
    t=np.arange(n);u=np.arange(n,n+h)
    ma,pp,sig,sh=trendfit(z,m,2.1);std=max(sig,np.std(z)*.08,1e-6)
    adj=z-pp[t%m];ini=local(z,h,m,'b')-pp[u%m]
    aa=np.minimum(abs(np.diff(adj)),3*sig)
    noise=max(.0001,np.mean(aa)*.86)
    def avg(k,j):
        v=adj[max(0,k-j):k]
        return .65*np.mean(v)+.35*np.median(v) if len(v)>0 else adj[0]
    va=np.array([[avg(k,j) for j in [3,8,16,32]] for k in range(n+1)])
    # project the future evolution conditional on level, short-term change and previous seasonal phase
    shape=np.stack([va[:,0]-va[:,2],va[:,1]-va[:,3],va[:,2]-va[:,3]],axis=1)
    scale=np.mean(abs(shape),axis=0)+noise*.85
    dshape=np.mean(np.minimum(6,((shape-shape[-1])/scale)**2),axis=1)
    dlevel=((va[:,1]-va[-1,1])/(noise+np.std(adj)*.40+1e-6))**2
    nyr=n/m;s0=sh
    # after removing estimated seasonal profile, retain mild matching of the target calendar slot
    out=[]
    for f in range(1,h+1):
        end=t; origins=t-f+1
        ix=origins>=3
        dif=(end-(n+f-1))%m
        phase=(dif==0)*1.
        wt=(1+(max(1,min(nyr,8))*.75+s0*5)*phase)*2**((end-n+1)/(m*4.5))
        if method.startswith('dist'):
            # Sample adjusted outcomes from the empirical distribution, shifting for changes in latent level
            lev=ma[end];frsh=.6
            v=adj+(ini[f-1]-lev)*frsh
            w=wt*(.4+.6*np.exp(-.5*((ma-ini[f-1])/(std+np.std(adj)*.4))**2))
        else:
            o=origins.clip(0,n)
            w=wt*ix*np.exp(-.7*dshape[o]-.33*np.minimum(dlevel[o],7))+.002*ix
            l=.55*va[o,1]+.30*va[o,2]+.15*va[o,0]
            # shift partially for changes in starting level, preserving some historical mean reversion
            ld=.6 if 'r' not in method else .25
            l0=.55*va[-1,1]+.30*va[-1,2]+.15*va[-1,0]
            v=adj+ld*(l0-l)
            if w.sum()<.1:v=adj+.6*(ini[f-1]-ma);w=wt
        est=robustloc(v,w,loss)
        k=min(1,(n/(m*4))**.5)
        frac=(.75 if method!='knn0' else 1.)*k
        out.append((1-frac)*ini[f-1]+frac*est+pp[(n+f-1)%m])
    return invert(np.array(out),sc,shift,power)
