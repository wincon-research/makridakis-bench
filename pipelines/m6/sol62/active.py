import numpy as np
from scipy.linalg import solve
from validate import *
from portfolio import *

def drift_matrices(d,ix,half=350):
    ret=np.expm1(np.diff(d['logp'],axis=0)).clip(-.28,.28)
    V=[]; MK=[]
    for t in ix:
        r=ret[max(0,t-1260):t]
        a=np.arange(len(r))
        ok=np.isfinite(r)
        rr=np.nan_to_num(r)
        wt=2.**((a-a[-1])/half)
        v=(wt@rr)/(wt@ok+70)
        V.append(v)
        MK.append((wt@np.nanmean(r,axis=-1))/(wt.sum()+70))
    return np.stack(V),np.array(MK)

def ridgeport(va,mean,cap=.06,positive=False):
    w=np.stack([solve(c,a,assume_a='pos') for c,a in zip(va,mean)])
    w=np.nan_to_num(w)
    if positive: w=w.clip(min=0)
    w=normalize(w)
    for _ in range(8):
        w=normalize(np.clip(w,-cap,cap))
    return w

def blend_prior(beta, hist, market, kind='market', a=.4):
    beta=fill_cs(beta,1)
    beta=np.clip(beta,-3,2.2)
    # Long-run market average is shrunken towards a positive premium.
    pmk=.5*market[:,None]+.5*.00045
    if kind=='constant': return pmk*(1-a)+hist*a
    if kind=='market': return pmk*(.25+.75*beta)*(1-a)+hist*a
    if kind=='capm': return pmk*beta*(1-a)+hist*a
    if kind=='bab': return pmk*(.60+.40*beta)*(1-a)+hist*a
    if kind=='inter': return pmk*(.40+.60*beta+.16*np.minimum(beta-1,0)**2)*(1-a)+hist*a
    raise KeyError(kind)

if __name__=='__main__':
    d=dict(np.load('/tmp/panel0.npz')); z=dict(np.load('/tmp/port0.npz'))
    ix=z['ix']; va=z['Va']; eq=z['eq']
    get=lambda name:fill_cs(columns(d,[name],ix).squeeze(-1),1)
    b=get('beta120')*.75+get('beta252')*.25
    wg=.60*normalize(np.maximum(get('beta120'),.35)**-1.4)+.40*eq
    eval_port(d,ix,wg,'CURRENT')
    df1,mk=drift_matrices(d,ix,180)
    df2,_=drift_matrices(d,ix,540)
    df3,_=drift_matrices(d,ix,1800)
    outs={}
    for tag,dr in (('fast',df1),('slow',df2),('vslow',df3)):
        for m in ('constant','market','capm','bab','inter'):
            for a in (.0,.25,.50,.85,1):
                if a==0 and tag!='slow':continue
                if a==1 and m!='constant': continue
                x=blend_prior(b,dr,mk,m,a)
                for pos in (True,False):
                    w=ridgeport(va,x,.045,pos)
                    nm=f'{tag} {m} {a} {pos}'
                    eval_port(d,ix,w,nm)
                    q=normalize(.6*w+.4*wg)
                    eval_port(d,ix,q,'mix '+nm)
                    outs[nm]=w
    print('exposure specific',flush=True)
    beta=fill_cs(columns(d,['beta120'],ix).squeeze(-1),1)
    h=normalize(np.maximum(beta,.35)**-1.45)
    capw=normalize(np.minimum(h,.06))
    for exp,lo,cap in ((1.2,.25,.05),(1.5,.28,.04),(1.5,.35,.06),(1.5,.40,.09),(1.7,.35,.06),(1.6,.35,.11),(2,.35,.1)):
        w=normalize(np.maximum(beta,lo)**-exp)
        for _ in range(6):w=normalize(np.minimum(w,cap))
        for j in (0,.35):
            q=(1-j)*w+j*eq
            eval_port(d,ix,q,f'capped {exp} {lo} {cap} {j}')
    for nm,sg in [('orth',get('b_orth_sd60_q')),('non_conn',-get('con_q')),('mom',get('rmom60_q')),('risk_quality',.5*get('b_orth_sd60_q')-.5*get('con_q'))]:
        for mode in ('raw','inv','neutral'):
            wp=np.stack([alpha_port(v,ai,mode,bb) for v,ai,bb in zip(va,sg,b)])
            for a in (.12,.30,.45):
                q=normalize((1-a)*wg+a*wp)
                eval_port(d,ix,q,f'alt {nm} {mode} {a}')
                outs[f'alt {nm} {mode} {a}']=q
    vix=np.maximum(-b-1.0,0)
    for a in (.005,.015,.025,.04):
        s=wg.copy()
        s-=np.minimum(1,vix)*a
        s=normalize(s)
        eval_port(d,ix,s,f'reduce tail risk {a}')
        outs[f'vix_{a}']=s
    np.savez('/tmp/active0.npz',ix=ix,**outs)

def current_alloc(d,ix, use_alpha=.15):
    inv=fill_cs(columns(d,['beta120'],ix)[...,0],1.)
    b=.75*inv+.25*fill_cs(columns(d,['beta252'],ix)[...,0],1.)
    long=normalize(np.maximum(inv,.35)**-1.65)
    for _ in range(8): long=normalize(np.minimum(long,.07))
    long=.90*long+.10/long.shape[1]
    col=fill_cs(columns(d,['b_orth_sd60_q','con_q'],ix)[...,0],0)
    va=np.stack([covmatrix(d['logp'],t,350,80,.38)[0] for t in ix])
    delta=np.stack([alpha_port(v,ci,'neutral',bi) for v,ci,bi in zip(va,col,b)])
    return normalize((1-use_alpha)*long+use_alpha*delta)

def trailing_probs(d,ix,base,halves=(365,800)):
    out=[]
    for t,p in zip(ix,base):
        j=np.arange(max(0,t-1249),t-H+1)
        c=d['c'][j]
        parts=[]
        for h in halves:
            ww=2.**((j-j[-1])/h)
            counts=np.stack([ww@(c==k) for k in range(5)],axis=-1)
            freq=(counts+2)/(counts.sum(-1,keepdims=True)+10)
            parts.append(freq)
        out.append(.22*p+.78*np.mean(parts,axis=0))
    return balance(np.stack(out))
