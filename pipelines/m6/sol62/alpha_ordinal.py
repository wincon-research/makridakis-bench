"""A complementary ordinal opinion derived from the residual-return ridge."""
import numpy as np
from scipy.stats import rankdata
from rewalk import prepare,apply
from refresh import components
from ordinal_reliability import calibration_fit,update_p
from alpha_models import alpha_design,alpha_ridge,ridge_inputs
from validate import H,columns,fill_cs,datesplits,balance,rps,report_prob
from scipy.special import ndtri

SCORES=np.array([-1.4,-.60,0.,.60,1.4])

def residual_signal(d,ix,p,a,mode='plain'):
    z=a.copy()
    if mode=='variance':
        from validate import vol
        z=z*vol(d,ix)
    if mode in ('neutral','orth'):
        beta=fill_cs(columns(d,['beta120'],ix)[...,0],1)
        for i in range(len(ix)):
            fac=[np.ones(p.shape[1]),beta[i]]
            if mode=='orth':fac.append(p[i]@SCORES)
            f=np.stack(fac,axis=1)
            z[i]-=f@np.linalg.lstsq(f,z[i],rcond=None)[0]
    if mode=='rank':
        return ndtri((rankdata(z,axis=1)-.5)/z.shape[1])
    return ((z-z.mean(1,keepdims=True))/(z.std(1,keepdims=True)+1e-9)).clip(-2.6,2.6)

def adjusted_probs(p,z,tilt):
    logits=tilt*z[...,None]*SCORES
    return balance(p*np.exp(logits))

if __name__=='__main__':
    root='/tmp/fit11'
    d,ix,b,h,t,n,f=components()
    a,ss,co,_=prepare(d,ix,b,h,t,n,f,np.load(root+'/smooth_oof.npz'))
    T,N,S=[np.load(root+'/rolling/'+k) for k in ('tree_vol.npz','nn_vol.npz','smooth_oof.npz')]
    q,z,v,_=prepare(d,ix,b,h,T,N,f,S)
    a=apply(d,ix,a,h,.25*co+.75*v,ss)
    dv,cf=calibration_fit(d,ix,a,len(d['logp'])-1,75,.006,'mirror')
    p=update_p(a,.30*dv)
    _,y,bet,_=alpha_design(d,'full')
    oo=np.concatenate([alpha_ridge(d,y,tr,va,.9,'full') for tr,va in datesplits(len(y))])
    report_prob(d,ix,p,'incumbent')
    for km in ('plain','variance','neutral','orth','rank'):
        z=residual_signal(d,ix,p,oo,km)
        for t0 in (-.075,-.035,.035,.075,.13):
            w=adjusted_probs(p,z,t0)
            report_prob(d,ix,w,f'{km} {t0}')
        dp=adjusted_probs(p,z,.11)-p
        cp=dp.cumsum(-1)[...,:4]
        k=d['c'][ix]; m=(k>=0)[...,None]
        D=((cp**2)*m).mean((1,2))
        E=(cp*((k[...,None]<=np.arange(4))-p.cumsum(-1)[...,:4])*m).mean((1,2))
        def mix(cut,hl,sh=.001):
            ok=ix+H<=cut
            if ok.sum()<150:return 0.
            w=2**((ix[ok]-cut)/hl);w/=w.sum()
            return float(np.clip((w@E[ok])/(w@D[ok]+sh),-.5,.8))
        for hd in (85,260,700):
            g=np.array([mix(j,hd) for j in ix])
            w=balance(np.maximum(1e-7,p+g[:,None,None]*dp))
            report_prob(d,ix,w,f'{km} fitted {hd}')
            np.save(f'{root}/alpha_prob_{km}_{hd}.npy',mix(len(d['logp'])-1,hd))
