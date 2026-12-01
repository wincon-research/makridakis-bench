import numpy as np
from evaluate import balance
def last(p,w,v,c,dy,err,method=1):
    cov=(.94*c+.06*np.eye(len(v)))*np.outer(v,v);risk=lambda x:np.sqrt(max(1e-15,x@cov@x));sr=np.sqrt((np.diag(cov)+cov.mean()-2*cov.mean(0)).clip(1e-9))
    x=sum(dy[k]/risk(dy[k]) for k in ['pca1600rob','pca520rob','pca1600avg']);sw=x/risk(x);coef=.10
    if method==2:coef=.17
    wx=w+sw*coef*risk(w);wx*=abs(w).sum()/abs(wx).sum()
    A=cov@sw;view=((A-A.mean())/sr).clip(-2,2)
    mu=.6*err['400']+.4*err['2000'];qt=np.arange(5)-2
    # regularized counterweight to indefinite extrapolation of asset-specific historical winners.
    adj=qt[None,:]*(.030*view[:,None]-.075*mu[:,:1])+.085*(qt*qt-2)*mu[:,1:]
    return balance(p*np.exp(adj)),wx
def validate():
    from score3 import cal
    from evaluate import rps
    a=np.load('/tmp/current.npz');vu=np.load('/tmp/var.npz');z=np.load('/tmp/data.npz');ts=a['ts'];w=a['w'];Y=a['Y'];sel=(ts>=480)&(ts+20<=ts[-1]);p=cal(a['p'],.54*vu['ridge']+.46*vu['tree'],.45);V=z['M'];C=z['D'];fw=a['fw'];gross=abs(w).sum(-1)
    lv=np.nanmedian(z['X'][:,:,list(z['n']).index('vs10')],axis=1);cf=np.mean(abs(p@(np.arange(5)-2)),axis=1);w=w*np.clip(.92-.43*np.tanh(2*lv)+.14*np.tanh(8*(cf-.13)),.25/gross.clip(.25),1/gross.clip(.25))[:,None]
    a=np.load('/tmp/dyn.npz');W=a['w'];K=a['keys'];E={k:v for k,v in np.load('/tmp/peererr.npz').items()};P=[];O=[]
    for i in np.where(sel)[0]:
        pp,ww=last(p[i],w[i],V[i],C[i],dict(zip(K,W[i])),{k:v[i] for k,v in E.items()});P.append(pp);O.append(ww)
    rr=np.log1p(np.einsum('tij,tj->ti',fw[sel],np.stack(O)));pp=balance(np.where(np.isfinite(Y[sel])[...,None],P,np.nan));print(rps(pp,Y[sel]),rr.mean()/rr.std()*16,[round(rr[k::7].sum()/rr[k::7].std(ddof=1),2) for k in range(7)])
if __name__=='__main__':validate()
