import numpy as np
import lightgbm as lgb
from scipy.special import expit,logit
from validate import H, datesplits,vol,base_probability,balance,report_prob

def tree_cols(d,mode):
    if mode=='vol':
        names=tuple('sd rsd b_orth_sd beta skew ac down ev erv con pdisp pbread beta vr'.split())
    elif mode=='full':
        names=tuple('sd rsd b_orth_sd beta skew ac down ev erv con pdisp pbread vr mom rmom sr draw mint rev asc rel p peer'.split())
    else: return np.arange(len(d['names']))
    idx=[]
    for i,n in enumerate(d['names']):
        if str(n).startswith(names) and not n.startswith('retlag'):idx.append(i)
    return idx

def fit(d, ix, base, mode, threads=4, rounds=120):
    cols=tree_cols(d,mode)
    xx=d['x'][ix][...,cols].reshape(-1,len(cols))
    yy=d['c'][ix].ravel()
    ok=yy>=0
    offsets=logit(base[ix].cumsum(-1)[...,:4].reshape(-1,4).clip(.0001,.9999))
    wt=np.broadcast_to((.7+.3*np.linspace(0,1,len(ix)))[:,None],d['c'][ix].shape).ravel()
    param={'objective':'binary','learning_rate':.025,'num_leaves':7 if mode=='vol' else 9,'min_data_in_leaf':500,'feature_fraction':.7,'lambda_l2':25,'num_threads':threads,'verbosity':-1,'max_bin':64,'deterministic':True,'force_col_wise':True}
    mods=[]
    for k in range(4):
        dx=lgb.Dataset(xx[ok],label=(yy[ok]<=k),init_score=offsets[ok,k],weight=wt[ok])
        mods.append(lgb.train(param,dx,num_boost_round=rounds))
    return mods
def predict(d, ix, base, mode, mods, rounds=100):
    cols=tree_cols(d,mode)
    xx=d['x'][ix][...,cols].reshape(-1,len(cols))
    p=base[ix]
    offsets=logit(p.cumsum(-1)[...,:4].clip(.0001,.9999))
    a=np.stack([m.predict(xx,num_iteration=rounds,raw_score=True,num_threads=3).reshape(p.shape[:-1]) for m in mods],axis=-1)
    c=np.sort(expit(a+offsets),axis=-1)
    return balance(np.diff(np.concatenate((np.zeros_like(c[...,:1]),c,np.ones_like(c[...,:1])),axis=-1),axis=-1))

def bases(d):
    v=vol(d,np.arange(len(d['c'])),'blend')
    return base_probability(np.zeros_like(v),v)

if __name__=='__main__':
    import argparse
    pa=argparse.ArgumentParser();pa.add_argument('--preds',default=None);pa.add_argument('--mode',default='full');pa.add_argument('--final',type=int);pa.add_argument('--input',default='/tmp/panel0.npz');a=pa.parse_args()
    d=dict(np.load(a.input)); b=bases(d)
    if a.final:
        ix=np.arange(100,len(b)-H)
        mods=fit(d,ix,b,a.mode,rounds=a.final)
        for i,m in enumerate(mods):m.save_model(f'tree_{a.mode}_{i}.txt')
        quit()
    outs={k:[] for k in (20,50,95,150)};iout=[]
    for tr,va in datesplits(len(b)):
        mods=fit(d,tr,b,a.mode,rounds=max(outs))
        print('trained fold',va[0],flush=True)
        iout.extend(va)
        for n in outs:outs[n].append(predict(d,va,b,a.mode,mods,n))
    ix=np.array(iout);out={str(k):np.concatenate(v) for k,v in outs.items()}
    np.savez(a.preds or '/tmp/tree_'+a.mode+'.npz',ix=ix,**out)
    report_prob(d,ix,b[ix],'base')
    for n,p in out.items():
        for w in (.35,.7,1):
            report_prob(d,ix,w*p+(1-w)*b[ix],f'tree {a.mode} {n} {w}')
