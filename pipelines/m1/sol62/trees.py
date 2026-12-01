import os
os.environ['OMP_NUM_THREADS']='5'
os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,time
import numpy as np
import lightgbm as lgb
from data import H,unpack,split,metrics,row_weights

def combo(d):
    F=d['F']
    S=d['S']
    f=d['meta'][:,5]
    v0=.60*S[:,:,22]+.18*S[:,:,16]+.12*S[:,:,18]+.10*S[:,:,21]
    return v0

def pointview(d, take, variant=0):
    ix,jx=np.where(take)
    F=d['F']
    S=d['S']
    G=d['G']
    ix2=ix[:,None]
    row=F[ix].copy()
    base=combo(d)[ix,jx]
    # Center level features consistently in origin coordinates; context long-run
    # features and horizon-wise candidate forecasts remain separate.
    if variant%2==0:
        X=np.hstack([row,S[ix,jx],G[ix,jx],d['B'][ix,jx,None],base[:,None]])
    else:
        cols=np.r_[0:50,50:146,194:242,278:334]
        X=np.hstack([row[:,cols],S[ix,jx]-base[:,None],G[ix,jx],d['B'][ix,jx,None]-base[:,None],base[:,None]])
    return X,ix,jx,base

def predict(d,models):
    h=d['meta'][:,3]; valid=np.arange(1,H+1)<=h[:,None]
    out=combo(d)
    for model,variant,coeff,it in models:
        X,i,j,base=pointview(d,valid,variant)
        z=model.predict(X,num_iteration=it,num_threads=4)
        out[i,j]+=float(coeff)*(np.log(np.clip(z,.065,5)) if variant in (0,1,4,5,8,9) else np.clip(z,-2.7,1.65))
    return out

def train(folds,variants,fn='trees',rep=0):
    with np.load('/tmp/research/data.npz') as zz:d={k:zz[k] for k in ('meta','F','S','G','Y','B')}
    ii,k,n,h,m,f,c,pos,sc=unpack(d)
    def score(p,v,label):
        return metrics(p,d['Y'],v,f,label)
    for v in variants:
      for fold in folds:
        tf,vf=split(d,fold)
        X,i,j,base=pointview(d,tf,v)
        target=d['Y'][i,j]-base
        wr=row_weights(d,tf)[i]
        if v in (0,1,4,5,8,9):
            w=wr*np.exp(-np.clip(target,-(2.65 if v<4 else 1.5 if v<8 else 4.),2.5))
            yy=np.exp(np.clip(target,-3.35,1.55))
            ob='regression_l1'; aa={}
        else:
            # Symmetric log likelihood with preferential influence on downward
            # deviations. Huber objective prevents isolated tails from dominating.
            w=wr*np.exp(-np.clip(target,-1.05,1.6)*(0.75 if v==2 else 1.0))
            yy=np.clip(target,-3.,1.7)
            ob='huber'; aa={'alpha':.085 if v==2 else .13}
        Xv,iv,jv,basev=pointview(d,vf,v)
        par=dict(objective=ob,verbosity=-1,learning_rate=.043 if v<4 else .039,num_leaves=19 if v%2==0 else 31,
                 min_data_in_leaf=150 if v%2==0 else 100,feature_fraction=.73 if v%2==0 else .64, bagging_fraction=.8,bagging_freq=3,
                 num_threads=5,seed=127+37*rep,deterministic=True,force_col_wise=True,lambda_l2=2.,max_bin=127,metric='None',**aa)
        print('train',v,fold,X.shape, time.strftime('%T'),flush=True)
        dd=lgb.Dataset(X,label=yy,weight=w,categorical_feature=[3,4],free_raw_data=True)
        mdl=lgb.train(par,dd,num_boost_round=250 if v<4 else 165)
        if fold:
            score(combo(d),vf,f'base fold{fold}')
            out=combo(d); qs=[]
            steps=(35,65,100,150,200,250) if v<4 else (35,65,100,150)
            for it in steps:
                z=mdl.predict(Xv,num_iteration=it,num_threads=4)
                z=np.log(np.clip(z,.065,5)) if v in (0,1,4,5,8,9) else np.clip(z,-2.7,1.65)
                qs.append(z)
                for coeff in [.5,1.]:
                    out[iv,jv]=basev+coeff*z
                    score(out,vf,f'Tree {v} {it} {coeff:g}')
            np.savez_compressed(f'/tmp/research/{fn}_{v}_{fold:g}_{rep}.npz',i=iv,j=jv,q=np.array(qs),steps=steps)
        else:
            mdl.save_model(f'/tmp/research/{fn}_{v}_{rep}.txt',num_iteration=200 if v<4 else 150)
        del X,Xv,dd,mdl

if __name__=='__main__':
    folds=[float(x) for x in sys.argv[1].split(',')]
    variants=[int(x) for x in sys.argv[2].split(',')]
    train(folds,variants,rep=int(sys.argv[3]) if len(sys.argv)>3 else 0)
