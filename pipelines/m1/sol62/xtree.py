import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='4'
import numpy as np
import lightgbm as lgb
from core import H
from data import unpack,split,metrics,row_weights
import sys,time

def anchor(d,v):
    p=d['P']; s=d['S']
    if v%5==0:return .35*p[:,:,11]+.20*p[:,:,15]+.27*p[:,:,20]+.18*p[:,:,13]
    if v%5==1:return .32*p[:,:,11]+.17*p[:,:,15]+.21*p[:,:,19]+.15*p[:,:,16]+.15*p[:,:,20]
    if v%5==2:return .50*p[:,:,11]+.28*p[:,:,20]+.22*p[:,:,18]
    if v%5==3:return .49*p[:,:,15]+.18*p[:,:,20]+.18*p[:,:,4]+.15*p[:,:,14]
    return .25*p[:,:,11]+.25*p[:,:,15]+.25*p[:,:,19]+.25*p[:,:,16]

def point(d,take,v):
    i,j=np.where(take); f=d['F'][i]
    p=d['P'][i,j]
    g=d['G'][i,j]
    e=d['E'][i]
    aa=anchor(d,v)[i,j]
    c1=np.stack([np.abs(p[:,11]-p[:,17]),p[:,11]-p[:,15],p[:,22]-p[:,20],p[:,0]-p[:,20],p[:,17]-p[:,19],
           d['F'][i,0]/np.maximum(1.,d['F'][i,2]),d['F'][i,0]/d['F'][i,1],np.maximum(0,e[:,3])*g[:,1],e[:,-7]*g[:,1]],1)
    if v%5 in (0,2,4):
        ff=f[:,np.r_[0:6,7:50,50:194,194:206,242:248,278:334]]
    elif v%5==1:
        ff=f[:,np.r_[0:6,7:50,50:194:2,278:334]]
    else:
        ff=f[:,np.r_[0:50,50:194,194:230,242:278,278:334]]
    ps=p if v%5 in (0,3) else p-aa[:,None]
    X=np.hstack([ff,e,ps,g,aa[:,None],c1]).astype(np.float32)
    return X,i,j,aa

def transform(z,v):
    return np.clip(z,-3.,2.) if v%5 in (2,3) else np.log(np.clip(z,.038,6.))

def model_predict(d,path,v,it,threads=3):
    h=d['meta'][:,3]
    vmask=np.arange(1,H+1)<=h[:,None]
    X,i,j,aa=point(d,vmask,v)
    model=lgb.Booster(model_file=str(path))
    its=(it,) if isinstance(it,int) else it
    z=np.mean([transform(model.predict(X,num_iteration=j0,num_threads=threads),v) for j0 in its],axis=0)
    out=anchor(d,v)
    out[i,j]=aa+z
    return out

def train(d,v,fold,rep,cpus):
    i0,k,n,h,m,f,c,pos,sc=unpack(d)
    tf,vf=split(d,fold)
    if rep>0:
        gen=np.random.default_rng(893+23*rep)
        # Journey-level bagging to reduce correlated windows across each seed.
        main=gen.choice([.0,.55,1.,1.55],size=int(i0.max())+1,p=[.11,.21,.47,.21])
    else: main=np.ones(int(i0.max())+1)
    X,i,j,b=point(d,tf,v)
    y=d['Y'][i,j]-b
    rw=row_weights(d,tf)[i]*main[i0[i]]
    if v in (0,1,5,6,9,10,11,14,15,16,19):
        cap=(2.5,1.7,0,0,2.5)[v%5] + max(0,v//5-1)*.55
        weight=rw*np.exp(-np.clip(y,-cap,2.))
        target=np.exp(np.clip(y,-3.40,2.0))
        ob='regression_l1'; zz={}
    elif v%5 in (2,3):
        cap=1.35 if v%5==2 else 1.75
        cp=.8 if v%5==2 else 1.
        weight=rw*np.exp(-np.clip(y*cp,-cap,1.5))
        target=np.clip(y,-3.2,2.0)
        ob='regression_l1' if v<5 else 'huber'
        zz={} if v<5 else {'alpha':.14}
    else:
        cap=2.4+(v//5)*.30
        fi=1.0+0.6*np.clip(d['F'][i,10],0,.7)
        weight=rw*np.exp(-np.clip(y*fi,-cap,2.25))
        target=np.exp(np.clip(y,-3.7,1.9))
        ob='regression_l1'; zz={}
    if v>=10:
        rw2=np.log1p(d['F'][i,0])/4.5
        weight*=np.clip(rw2,.4,1.04)
    if v>=15:
        r=(d['F'][i,0]/np.maximum(1.,d['F'][i,2]))
        weight*=np.maximum(.32,np.minimum(1.17,r*.45))
    dd=lgb.Dataset(X,label=target,weight=weight,categorical_feature=[3,4])
    params=dict(objective=ob,verbosity=-1,learning_rate=.052 if v in (1,3) else .038,num_leaves=[31,24,31,52,24][v%5],
             min_data_in_leaf=[160,240,180,130,175][v%5],feature_fraction=[.64,.80,.72,.60,.69][v%5],bagging_fraction=.78,
             bagging_freq=3,num_threads=cpus,seed=824+rep*319,deterministic=True,force_col_wise=True,
             lambda_l2=2.8, max_bin=127,metric='None',**zz)
    print('xtree',v,fold,rep,X.shape,time.strftime('%T'),flush=True)
    its=(65,115,180,260,370) if v<10 else (65,115,180,260,370,500)
    mdl=lgb.train(params,dd,num_boost_round=its[-1])
    if fold:
        Xv,iv,jv,bv=point(d,vf,v)
        qs=[]
        out=anchor(d,v)
        for it in its:
            z=transform(mdl.predict(Xv,num_iteration=it,num_threads=cpus),v)
            qs.append(z+bv)
            out[iv,jv]=bv+z
            metrics(out,d['Y'],vf,f,f'XTree {v} {it}')
        np.savez_compressed(f'/tmp/research/xt_{v}_{fold:g}_{rep}.npz',i=iv,j=jv,q=np.array(qs),steps=its)
    else:
        mdl.save_model(f'/tmp/research/xt_{v}_{rep}.txt')

if __name__=='__main__':
    with np.load('/tmp/research/data.npz') as zi:d={x:zi[x] for x in ('S','F','G','Y','meta')}
    with np.load('/tmp/research/extra.npz') as zi:d.update({x:zi[x] for x in zi.files})
    folds=[float(t) for t in sys.argv[1].split(',')]
    vs=[int(t) for t in sys.argv[2].split(',')]
    reps=[int(t) for t in sys.argv[3].split(',')]
    cpus=int(sys.argv[4])
    for r in reps:
        for v in vs:
            for f in folds:
                train(d,v,f,r,cpus)

def refit_and_predict(context,query,v=1):
    """Source-only fallback when no fitted artifact is supplied."""
    from data import split,row_weights
    fit,_=split(context,0.)
    pp=anchor(query,v)
    if fit.sum()<2000:return pp
    X,i,j,aa=point(context,fit,v)
    yy=context['Y'][i,j]-aa
    weight=row_weights(context,fit)[i]*np.exp(-np.clip(yy,-1.9,2.))
    target=np.exp(np.clip(yy,-3.35,1.8))
    ds=lgb.Dataset(X,label=target,weight=weight,categorical_feature=[3,4],free_raw_data=True)
    params=dict(objective='regression_l1',verbosity=-1,learning_rate=.059,num_leaves=24,
                min_data_in_leaf=160,feature_fraction=.73,bagging_fraction=.81,bagging_freq=3,
                num_threads=4,seed=824,deterministic=True,force_col_wise=True,lambda_l2=3.,max_bin=95,metric='None')
    mdl=lgb.train(params,ds,num_boost_round=155)
    mask=np.arange(1,H+1)<=query['meta'][:,3,None]
    X0,i,j,b=point(query,mask,v)
    pp[i,j]=b+transform(mdl.predict(X0,num_threads=4),v)
    return pp
