"""Regularized online asset-level correction estimated on matured OOF residuals."""
import numpy as np
from validate import H,balance,report_prob,rps
from refresh import raw,components
from neural import horizon_blend
from statecal import moments,estimate,BLEND,corrections

def previous_predictions(d,ix,b,h,t,n,f):
    pre=raw(d,ix,b,h,t,{'10':horizon_blend(n['10'],n['5'],n['18'])},f,.24)
    x,y=moments(pre,h,d,ix)
    cf=np.stack([.45*estimate(x,y,ix,j)+.55*estimate(x,y,ix,j,half=65,reg=.00065) for j in ix])
    return balance(np.maximum(pre+BLEND*np.einsum('tnqk,tk->tnq',corrections(pre,h,d,ix),cf),1e-7))

def matured_asset_bias(p,c,ix,cut,half=130,mode='both'):
    sel=ix+H<=cut
    c=c[sel];p=p[sel]
    r=np.where((c>=0)[...,None],(c[...,None]==np.arange(5))-p,0.)
    w=2.**((ix[sel]-cut)/half)
    if not sel.any():return np.zeros(p.shape[1:])
    raw=np.einsum('t,tnk->nk',w,r)/(30+np.einsum('t,tn->n',w,c>=0))[:,None]
    raw=.13*np.tanh(raw/.13)
    if mode=='odd':raw=.5*(raw-raw[:,::-1])
    if mode=='even':raw=.5*(raw+raw[:,::-1])
    return raw

def apply_bias(p,coeff):
    return balance(np.maximum(p+coeff,1e-8))

if __name__=='__main__':
    d,ix,b,h,t,n,f=components()
    p=previous_predictions(d,ix,b,h,t,n,f)
    c=d['c'][ix]
    report_prob(d,ix,p,'Incumbent')
    for m in ('both','even','odd'):
        for hl in (35,65,130,275,540):
            vv=np.stack([matured_asset_bias(p,c,ix,t,hl,m) for t in ix])
            for s in (.10,.22,.38,.6):
                q=apply_bias(p,s*vv)
                tag=f'{m}_{hl}_{s}'
                report_prob(d,ix,q,tag)
            np.save(f'/tmp/fit4/bias_{m}_{hl}.npy',matured_asset_bias(p,c,ix,len(d['logp'])-1,hl,m))
