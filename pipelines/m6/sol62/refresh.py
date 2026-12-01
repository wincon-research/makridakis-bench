"""Re-estimate the ensemble calibration on matured chronological predictions."""
import argparse
from pathlib import Path
import numpy as np
from validate import *
from active import trailing_probs
from ordinal_knn import cautious_update
from statecal import corrections,moments,estimate
from policy import diversified_alloc
from portfolio import covmatrix,alpha_port,normalize

def components():
    d=dict(np.load('/tmp/panel0.npz'))
    t=np.load('/tmp/tree_vol.npz'); s=np.load('/tmp/sim.npz'); n=np.load('/tmp/nn_vol.npz')
    ix=t['ix']
    assert (ix==s['ix']).all() and (ix==n['ix']).all()
    v=vol(d,ix);b=base_probability(v*0,v);h=s['emp1100_0.2']
    return d,ix,b,h,t,n,trailing_probs(d,ix,b)
def raw(d,ix,b,h,t,n,f,a=.19,it='50', ep='10', hist=.30):
    return cautious_update(d,ix,b,h,balance(.72*((.77-a-hist)*b+hist*h+.23*t[it]+a*n[ep])+.28*f))

def make(d,ix,b,h,t,n,f,a=.19,it='50',ep='10',hist=.30):
    p=raw(d,ix,b,h,t,n,f,a,it,ep,hist)
    x,y=moments(p,h,d,ix); cv=np.stack([estimate(x,y,ix,j) for j in ix])
    q=balance(np.maximum(p+.55*np.einsum('tnqk,tk->tnq',corrections(p,h,d,ix),cv),1e-7))
    return q,estimate(x,y,ix,len(d['logp'])-1)
if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--output-root',default='/tmp/fit1')
    pa.add_argument('--portfolio',action='store_true')
    a=pa.parse_args()
    d,ix,b,h,t,n,f=components()
    knobs=[(.19,'50','10',.30),(.24,'50','10',.30),(.28,'50','10',.30),(.24,'50','5',.30),(.24,'50','18',.30),(.24,'20','10',.30),(.24,'95','10',.30),(.24,'50','10',.24),(.24,'50','10',.35)]
    for pars in knobs:
        q,coef=make(d,ix,b,h,t,n,f,*pars)
        tag='-'.join(map(str,pars))
        report_prob(d,ix,q,tag)
        rr=rps(q,d['c'][ix])
        print(tag,'new20',rr[-20:].mean(),'last exact',rr[-1],flush=True)
        np.save(Path(a.output_root)/('coef_'+tag+'.npy'),coef)
        if pars==knobs[1]: qq=q
    if a.portfolio:
        w=diversified_alloc(d,ix)
        eval_port(d,ix,w,'previous model')
        b=fill_cs(columns(d,['beta120'],ix)[...,0],1.)
        c=np.stack([covmatrix(d['logp'],i,350,80,.38)[0] for i in ix])
        v=vol(d,ix)
        for direction in ('plain','variance','rank'):
            score=portfolio_score(qq)
            if direction=='variance': score=score*v/np.median(v,axis=1,keepdims=True)
            if direction=='rank': score=ndtri((rankdata(score,axis=1)-.5)/score.shape[1])
            al=np.stack([alpha_port(ci,s,'neutral',beta) for ci,s,beta in zip(c,score,b)])
            for l in (.08,.16,.22):
                ww=normalize(w+l*al)*np.abs(w).sum(1,keepdims=True)
                eval_port(d,ix,ww,f'alpha {direction} {l}')
