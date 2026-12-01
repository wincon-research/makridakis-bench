"""Assess meta-calibration on shorter, more deployment-like refit folds."""
import argparse
from pathlib import Path
import numpy as np
from refresh import components,raw
from validate import *
from neural import horizon_blend
from statecal import estimate,corrections,moments,BLEND
from family_cal import pooled_probability

def prepare(d,ix,b,h,t,n,f,s,port=False):
    net=n['10'] if port else .5*horizon_blend(n['10'],n['5'],n['18'])+.5*s['18']
    q=raw(d,ix,b,h,t,{'10':net},f,.24)
    A,B=moments(q,h,d,ix)
    def est(cut): 
        z=estimate(A,B,ix,cut)
        return z if port else .45*z+.55*estimate(A,B,ix,cut,half=65,reg=.00065)
    co=np.stack([est(x) for x in ix])
    return q,(b,h,t['50'],net,f),co,est(len(d['logp'])-1)

def apply(d,ix,p,h,co,src=None):
    u=balance(np.maximum(p+BLEND*np.einsum('tnqk,tk->tnq',corrections(p,h,d,ix),co),1e-7))
    if src is not None:u=pooled_probability(u,src,np.zeros(10))
    return u

if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--root',default='/tmp/fit7')
    a=pa.parse_args(); root=Path(a.root)
    d,ix,b,h,t,n,f=components()
    s=np.load(root/'smooth_oof.npz')
    T=np.load(root/'rolling'/'tree_vol.npz')
    N=np.load(root/'rolling'/'nn_vol.npz')
    S=np.load(root/'rolling'/'smooth_oof.npz')
    assert all(np.array_equal(ix, q['ix']) for q in (t,n,s,T,N,S))
    for port in (False,True):
        pu,su,cu,lu=prepare(d,ix,b,h,t,n,f,s,port)
        pv,sv,cv,lv=prepare(d,ix,b,h,T,N,f,S,port)
        print('portfolio' if port else 'probability')
        for a in (0,.25,.55,.75,1.):
            c=(1-a)*cu+a*cv
            for name,px,sx in [('old-refits',pu,su),('more-refits',pv,sv)]:
                q=apply(d,ix,px,h,c,None if port else sx)
                report_prob(d,ix,q,name+f' {a}')
            np.save(root/f'walk_{port}_{a}.npy',(1-a)*lu+a*lv)
