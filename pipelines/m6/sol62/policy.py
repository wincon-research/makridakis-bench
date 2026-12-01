import numpy as np
from scipy.optimize import brentq
from scipy.linalg import solve
from scipy.special import expit
from validate import *
from portfolio import *
from active import current_alloc,drift_matrices

def cap_simplex(x,cap=.065):
    # Bisection solves the projection onto a bounded cash simplex.
    low=np.min(x)-cap;high=np.max(x)
    for k in range(18):
        u=(low+high)*.5
        if np.clip(x-u,0,cap).sum()>1:low=u
        else:high=u
    return np.clip(x-(low+high)*.5,0,cap)
def fit_port(v,beta,bt=.55,mu=None,c=.06):
    # Quadratic risk with a soft beta target and local expected-return prior.
    bt0=beta.clip(-4.5,3.)
    sig=np.mean(np.diag(v))
    pu=.7*sig
    cov=v+pu*np.outer(bt0,bt0)
    av=pu*bt*bt0
    if mu is not None:av+=mu
    u=np.ones(len(beta))/len(beta)
    y=u.copy()
    ee=np.max(np.sum(abs(cov),axis=1))
    for i in range(50):
        w=cap_simplex(y-(cov@y-av)/ee,c)
        y=w+(i/(i+3))*(w-u)
        u=w
    return u/u.sum()

def local_multiples(d,ix):
    get=lambda n:fill_cs(columns(d,[n],ix)[...,0],0)
    uh=np.nanmedian(get('rmom60_q'),axis=1)
    mk1=get('market20').mean(1)
    mk2=get('market60').mean(1)
    mk3=get('market120').mean(1)
    std=get('mstd120').mean(1)
    vm=get('mvr').mean(1)
    dd=get('ddm').mean(1)
    br=get('mbr').mean(1)
    idv=get('div20').mean(1)
    lt=np.maximum(.003,std)
    return {'mom':np.tanh((.3*mk1+.35*mk2+.35*mk3)/(lt*np.sqrt(40))),
            'stress':np.tanh((-.47*mk2-.33*mk3-.2*dd)/(lt*np.sqrt(42))),
            'mvr':np.tanh(1.8*np.log(np.maximum(vm,.1))),
            'narrow':np.tanh(4*(.50-br)),
            'dd':np.tanh(-dd/(lt*np.sqrt(60))),
            'reldisp':np.tanh(np.log(np.maximum(idv,.002)/lt)*2),
            'vol':np.tanh((std-.009)/.004)}
def timing(w,signals,mode,rate=.36):
    ss=signals[mode]
    gain=np.clip(1+ss*rate,.45,1.)
    return w*gain[:,None]
def own_eval(d,ix,w,tag):
    a=eval_port(d,ix,w,tag)
    rr=np.expm1(np.diff(d['logp'],axis=0)); rr=np.nan_to_num(rr)
    vals=np.log1p(np.einsum('tn,thn->th',w,rr[ix[:,None]+np.arange(H)]))
    def ex(v):
        return str(np.round(1e3*v.mean(),3))+'/'+str(np.round(v.mean()/(v.std(ddof=1)+1e-9)*np.sqrt(len(v)),3))
    ss=local_multiples(d,ix)
    bad=ss['stress']>.38
    bad2=(ss['narrow']>.25)&(ss['mvr']>0)
    med=ss['mvr']>0.2
    print(f'{tag:33s} | stress {ex(vals[bad])} recent {ex(vals[-100:])} currlike {ex(vals[bad2])} riskup {ex(vals[med])}',flush=True)
    return a

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--mode',default='timing');a=ap.parse_args()
    d=dict(np.load('/tmp/panel0.npz'));z=dict(np.load('/tmp/port0.npz'))
    ix=z['ix']; va=z['Va']; eq=z['eq']
    get=lambda n:fill_cs(columns(d,[n],ix)[...,0],1)
    b=.65*get('beta120')+.35*get('beta252')
    ew=np.ones_like(b)/b.shape[1]
    sig=local_multiples(d,ix)
    cur=current_alloc(d,ix,.15)
    own_eval(d,ix,cur*.98,'Incumbent')
    if a.mode=='timing':
        ed=[]
        for k in ('mom','stress','mvr','narrow','dd','vol','reldisp'):
            for f in (-.55,-.28,.28,.55):
                ww=timing(cur,sig,k,f)
                own_eval(d,ix,ww,f'Exposure {k} {f}')
        for k in ('mom','stress','mvr','narrow','dd','vol','reldisp'):
            for sg in (-1,1):
                a=.15+(-.08*sg*sig[k])
                mix=(.28-.25*np.maximum(sg*sig[k],0))[:,None]
                w=normalize((1-mix)*cur+mix*ew)
                own_eval(d,ix,w,f'Mix with market {k} {sg}')
        for qa in (-.1,0,.18,.32,.43,.55):
            w=current_alloc(d,ix,qa)
            own_eval(d,ix,w,f'Quality {qa}')
        for nam in ('b_orth_sd120_q','rsd60_q','rmom60_q','ev90_q','con_q'):
            val=get(nam)
            u=np.stack([alpha_port(c,c0,'neutral',bb) for c,c0,bb in zip(va,val,b)])
            for a in (-.20,.20,.33):
                w=normalize(cur+a*u)
                own_eval(d,ix,w,f'Extra {nam} {a}')
        quit()
    else:
        # Estimate long-run drift cautiously; average factor contribution small relative
        # to one-day covariance gradients.
        drift,_=drift_matrices(d,ix,900)
        hor=(drift-np.median(drift,axis=1,keepdims=True))
        for mag in (0,.08,.18,.32):
            for target in (.50,.62,.75,.90):
                for g in (.06,):
                    w=np.stack([fit_port(c,bb,target,mag*a,g) for c,bb,a in zip(va,b,hor)])
                    own_eval(d,ix,w,f'Opt {mag} {target} {g}')
                    own_eval(d,ix,normalize(.65*w+.35*cur),f'Mix Opt {mag} {target} {g}')

def diversified_alloc(d,ix,beta_regime_mix=0.,mix_adaptive=False):
    old=current_alloc(d,ix,.15)
    beta=fill_cs(columns(d,['beta120'],ix)[...,0],1)
    beta2=fill_cs(columns(d,['beta252'],ix)[...,0],1)
    mat=np.stack([covmatrix(d['logp'],t,350,80,.38)[0] for t in ix])
    b=.65*beta+.35*beta2
    pos=np.stack([fit_port(c,bb,.60,c=.06) for c,bb in zip(mat,b)])
    state=local_multiples(d,ix)
    mix=np.clip(.54+.25*state['mvr'],.25,.85)[:,None] if mix_adaptive else .54
    w=normalize((1-mix)*old+mix*pos)
    old_alloc=.98*timing(w,state,'mom',-.22)
    if not beta_regime_mix:
        return old_alloc
    target=.60-.16*np.maximum(0,state['mvr'])+.07*np.maximum(0,state['mom'])
    adaptive=np.stack([fit_port(c,bb,bt,c=.06) for c,bb,bt in zip(mat,b,target)])
    alternative=.98*timing(normalize((1-mix)*old+mix*adaptive),state,'mom',-.22)
    return (1-beta_regime_mix)*old_alloc+beta_regime_mix*alternative

def rank_overlay(d,ix,p,w,mult=.13,orthogonal=False):
    """Add a small, dollar- and beta-neutral tilt toward expected higher quintiles."""
    b=fill_cs(columns(d,['beta120'],ix)[...,0],1.)
    score=p@np.array([-1.4,-.9,0.,.9,1.4])
    c=[covmatrix(d['logp'],i,350,80,.38)[0] for i in ix]
    if orthogonal:
        tilt=np.stack([allocation_neutral(ci,s,wi,beta) for ci,s,wi,beta in zip(c,score,w,b)])
    else:
        tilt=np.stack([alpha_port(ci,s,'neutral',beta) for ci,s,beta in zip(c,score,b)])
    return normalize(w+mult*tilt)*np.abs(w).sum(1,keepdims=True)
