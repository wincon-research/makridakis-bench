"""Direct expected residual-return regressions evaluated as portfolio tilts."""
import numpy as np
import lightgbm as lgb
from scipy.linalg import solve
from refresh import components,make
from validate import *
from portfolio import covmatrix,alpha_port,normalize
from policy import diversified_alloc,rank_overlay
from evaluate import portfolio_ir

def alpha_design(d,mode='risk'):
    nm=d['names']; x=d['x']; tt=len(x)
    keys=('beta','ev','sd','rsd','erv','ac','skew','asc','con','life','b_orth_sd','vr')
    ma=('mvr','mbr','macc','ddm','mstd','market20','div')
    momentum=('mom','rmom','p20','p60','p120','sr','draw','rel','mint')
    idx=[j for j,k in enumerate(nm) if k.startswith(keys+ma+(momentum if mode=='full' else ()))]
    f=x[...,idx].astype(np.float32)
    # Ex-ante beta, fitted without including the forward window.
    b=.75*fill_cs(columns(d,['beta120'])[...,0],1)+.25*fill_cs(columns(d,['beta252'])[...,0],1)
    y=d['y']
    mk=np.nanmean(y,axis=1,keepdims=True)
    res=y-(.85*b+.15)*mk
    resid=vol(d,np.arange(tt),'blend')*np.sqrt(H)
    y=((res-np.nanmean(res,axis=1,keepdims=True))/np.maximum(.025,resid)).clip(-2.5,2.5)
    return f,y,b,resid

def alpha_trees(x,y,tr,va,rounds=95):
    xx=x[tr].reshape(-1,x.shape[-1]); yy=y[tr].ravel()
    ok=np.isfinite(yy)
    p=dict(objective='huber',alpha=.8,num_leaves=6,min_data_in_leaf=600,
           learning_rate=.023,lambda_l2=50,feature_fraction=.62, max_bin=40,num_threads=3,
           verbosity=-1,force_col_wise=True,deterministic=True)
    weights=np.broadcast_to((.82+.18*np.linspace(0,1,len(tr)))[:,None],y[tr].shape).ravel()
    l=lgb.Dataset(xx[ok],label=yy[ok],weight=weights[ok])
    m=lgb.train(p,l,num_boost_round=rounds)
    xx=x[va].reshape(-1,x.shape[-1])
    return {i:m.predict(xx,num_iteration=i,num_threads=2).reshape(len(va),x.shape[1]) for i in (18,38,72)}

def alpha_ridge(d, y, tr, va, reg=.9, mode='risk'):
    fs='b_orth_sd60_q b_orth_sd120_q beta120_q sd20_q rsd90_q con_q life_q skew252_q vr_q p60_q rmom120_q rmom252_q rmom10_q'.replace('rsd90_q','erv90_q').split()
    z=np.nan_to_num(columns(d,fs))
    if mode=='risk':z=z[...,:9]
    z=z-z.mean(1,keepdims=True)
    r=z[tr].reshape(-1,z.shape[-1]); a=y[tr].ravel()
    ok=np.isfinite(a);r=r[ok]; a=a[ok]
    out=solve(r.T@r/len(r)+reg*np.eye(r.shape[1]),r.T@a/len(r),assume_a='pos')
    return z[va]@out

if __name__=='__main__':
    d,ix,b,h,t,n,f=components()
    pp,_=make(d,ix,b,h,t,n,f,.24)
    w=diversified_alloc(d,ix); curr=rank_overlay(d,ix,pp,w,.23)
    va=np.stack([covmatrix(d['logp'],i,350,80,.38)[0] for i in ix])
    def ev(k,w):
        q=portfolio_ir(d,ix,w)
        print(k,'IR median',round(np.median(q),4),'min',round(q.min(),4),flush=True)
        eval_port(d,ix,w,k)
    ev('incumbent',curr)
    allout={}
    for mode in ('risk','full'):
        x,y,bet,vol0=alpha_design(d,mode)
        out=[]
        for tr,v in datesplits(len(x)):
            a=alpha_trees(x,y,tr,v)
            a['ridge']=alpha_ridge(d,y,tr,v,.9,mode)
            out.append(a)
        for key in out[0]:
            pred=np.concatenate([q[key] for q in out])
            allout[f'{mode}_{key}']=pred
            beta=bet[ix]
            for rt in (0,1):
                s=pred if rt==0 else pred*vol0[ix]/np.median(vol0[ix],axis=1,keepdims=True)
                tilt=np.stack([alpha_port(c,z,'neutral',a) for c,z,a in zip(va,s,beta)])
                for z in (.08,.16):
                    ww=normalize(curr+z*tilt)*np.abs(curr).sum(1,keepdims=True)
                    ev(f'{mode}-{key}-{rt}-{z}',ww)
    np.savez('/tmp/directalpha3.npz',ix=ix,**allout)

RIDGE_NAMES='b_orth_sd60_q b_orth_sd120_q beta120_q sd20_q erv90_q con_q life_q skew252_q vr_q p60_q rmom120_q rmom252_q rmom10_q'.split()

def ridge_inputs(d,ix):
    z=np.nan_to_num(columns(d,RIDGE_NAMES,ix))
    return z-z.mean(1,keepdims=True)

def fit_direct_ridge(d, reg=.9):
    tr=np.arange(100,len(d['logp'])-H)
    _,y,_,_=alpha_design(d,'full')
    x=ridge_inputs(d,tr).reshape(-1,len(RIDGE_NAMES)); y=y[tr].ravel()
    ok=np.isfinite(y);x=x[ok];y=y[ok]
    return solve(x.T@x/len(x)+reg*np.eye(x.shape[1]),x.T@y/len(x),assume_a='pos')

def add_residual_alpha(d,ix,w,coef,mix=.13):
    b=.75*fill_cs(columns(d,['beta120'],ix)[...,0],1)+.25*fill_cs(columns(d,['beta252'],ix)[...,0],1)
    s=ridge_inputs(d,ix)@coef
    c=[covmatrix(d['logp'],i,350,80,.38)[0] for i in ix]
    alpha=np.stack([alpha_port(c0,z,'neutral',bb) for c0,z,bb in zip(c,s,b)])
    return normalize(w+mix*alpha)*np.abs(w).sum(1,keepdims=True)
