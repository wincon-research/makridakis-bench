import os,sys,time,json
import numpy as np
from pathlib import Path
import lightgbm as lgb
from common import *
from statmod import *

def groups(f):
    return np.minimum(f,3)

def flat_features(F,P,H,M,rows=None,steps=None,full=True):
    if rows is None:
        rows,steps=np.where(np.arange(P.shape[2])[None,:]<H[:,None])
    rowp=P[rows,:,steps]
    h=H[rows]
    pos=steps/h
    phase=(steps%M[rows])/M[rows]
    i1=np.minimum(steps+1,h-1)
    a=P[rows,22,steps]
    a0=P[rows,22,0]
    a1=P[rows,22,i1]
    a2=P[rows,22,h-1]
    feat=np.concatenate([F[rows,:217],rowp,(rowp-a[:,None])[:,[0,1,2,3,4,6,7,8,9,11,12,13,14,16,17,18,19,20,21]],
          np.stack((steps+1,h,pos,phase,(steps/M[rows]),a0,a1,a2,a-a0,a1-a,a2-a,a-P[rows,0,steps]),1)],axis=1,dtype=np.float32)
    return feat,rows,steps,a

def predictions(states,F,P,H,M,f):
    pred=P[:,22,:].copy()
    for g,model in states.items():
        idx=groups(f)==g
        if not np.any(idx):continue
        inds=np.flatnonzero(idx)
        for batch in np.array_split(inds,max(1,len(inds)//3500)):
            feat,rr,st,an=flat_features(F[batch],P[batch],H[batch],M[batch])
            z=model.predict(feat,num_threads=5)
            pred[batch[rr],st]=np.clip(an+z,-5,5)
    return pred

def load_models(path,tag):
    states={}
    for g in range(4):
        p=Path(path)/f'{tag}_{g}.txt'
        if p.exists():states[g]=lgb.Booster(model_file=str(p))
    return states

def training_samples(n,h,m,f,tail,rep,seed=995):
    rng=np.random.RandomState(seed)
    ids=np.arange(len(n))
    all_i=[]
    all_c=[]
    minhist=np.maximum(np.minimum(n//2,np.maximum(8,m*2)),np.where(f<=2,5,16))
    hi=np.maximum(0,np.minimum(n-minhist-(tail+1)*h,1152-80))
    low=(tail+1)*h
    for j in range(rep):
        cut=low.copy()
        if j:
            rand=(j-1+rng.rand(len(n)))/(rep-1)
            ct=(hi*rand**1.75).astype(np.int32)
            if j==1:
                ct=np.minimum(ct,np.floor(rng.rand(len(n))*h).astype(np.int32))
            cut+=ct
        keep=n-cut>=minhist
        if j>0: keep &= (hi>0)&(cut>low)
        all_i.append(ids[keep]);all_c.append(cut[keep])
    return np.concatenate(all_i),np.concatenate(all_c)

def train():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',default='val',choices=['val','val2','final'])
    ap.add_argument('--rep',type=int,default=7)
    ap.add_argument('--rounds',type=int,default=480)
    ap.add_argument('--tag',default='l1')
    ap.add_argument('--leaves',type=int,default=55)
    ap.add_argument('--lr',type=float,default=.062)
    ap.add_argument('--num-sample',type=int,default=6)
    ap.add_argument('--scope',default='0123')
    ap.add_argument('--jobs',type=int,default=5)
    ap.add_argument('--alpha',type=float,default=.080)
    ap.add_argument('--style',default='log')
    ap.add_argument('--cap',type=float,default=12.)
    ap.add_argument('--seed',type=int,default=995)
    ap.add_argument('--depth',type=int,default=-1)
    a=ap.parse_args()
    d=pack(read_records('/task'))
    y,n,h,m,f,c=d
    tail={'val':1,'val2':2,'final':0}[a.mode]
    val=np.load('/work/stats%d.npz'%max(1,tail))
    VAL=val['f']; VF=val['F']; VP=val['P']; VH=val['H']; VM=val['S']; VY=val['Y']; VD=val['D']; VR=val['R']
    I,C=training_samples(n,h,m,f,tail,a.rep,a.seed)
    gids=groups(f)
    rng=np.random.RandomState(9021+a.seed)
    vpred=VP[:,22,:].copy()
    t0=time.time()
    for g in map(int,a.scope):
        mask=(gids[I]==g)
        ids=I[mask];cuts=C[mask]
        print('group',g,'number of landmarks',mask.sum(),flush=True)
        F,P,Y,R,D=make(*d,ids,cuts)
        print('features',time.time()-t0,flush=True)
        H=h[ids];M=m[ids]
        nh=a.num_sample if g<3 else max(8,a.num_sample)
        frac=(np.arange(nh)[None,:]+rng.rand(len(H),nh))/nh
        step=(frac*H[:,None]).astype(np.int32)
        valid=np.concatenate((np.ones((len(H),1),bool),step[:,1:]!=step[:,:-1]),1)
        rows=np.repeat(np.arange(len(H)),nh)[valid.flatten()]
        steps=step[valid]
        feat,rows,steps,anchor=flat_features(F,P,H,M,rows,steps)
        label=Y[rows,steps]-anchor
        wd=np.clip(R*np.exp(P[:,22,:].mean(1))/np.maximum(D,1e-6),.07,150)
        # If the two losses give opposing preferences, retain the weighted median.
        weight=(1.+a.alpha*wd).clip(1,a.cap)[rows]
        if a.style=='vol':
            scale=(.025+.6*np.minimum(.8,np.exp(F[:,3]) + 1.7*np.abs(F[:,22])*H/np.minimum(n[ids],920)))
            label=label/scale[rows]
        weight*=np.minimum(1.,H[rows]/nh)
        validg=groups(VAL)==g
        vix=np.flatnonzero(validg)
        ff,rr,st,anc=flat_features(VF[vix],VP[vix],VH[vix],VM[vix])
        vtarget=VY[vix[rr],st]
        rd=(VR[vix]/np.maximum(VD[vix],1e-7))[rr]
        mv=1/VH[vix[rr]]
        if a.style=='vol':
            vs=.025+.6*np.minimum(.8,np.exp(VF[vix,3]) + 1.7*np.abs(VF[vix,22])*VH[vix]/np.minimum(np.exp(VF[vix,217-1]),920))
        dtrain=lgb.Dataset(feat,label=label,weight=weight,free_raw_data=True,params={'max_bin':91})
        dval=lgb.Dataset(ff,label=vtarget-anc,reference=dtrain,free_raw_data=False)
        def ev(p,dval):
            z=anc+p*(vs[rr] if a.style=='vol' else 1.)
            sm=200*np.tanh(np.minimum(np.abs(z-vtarget),6)*.5)
            ma=np.abs(np.exp(np.clip(z,-7,7))-np.exp(vtarget))*rd
            return 'owa_scaled',np.sum((sm+7.8*ma)*mv)/len(vix),False
        prm=dict(objective='regression_l1',metric='None',learning_rate=a.lr,num_leaves=a.leaves,max_depth=a.depth,
                 min_data_in_leaf=95,feature_fraction=.86,bagging_fraction=.89,bagging_freq=1,max_bin=91,
                 lambda_l2=1.6,verbosity=-1,num_threads=a.jobs,force_col_wise=True,seed=a.seed)
        print('fit',g,feat.shape,flush=True)
        calls=[lgb.log_evaluation(40),lgb.early_stopping(100,verbose=True)] if tail else [lgb.log_evaluation(80)]
        model=lgb.train(prm,dtrain,num_boost_round=a.rounds,valid_sets=[dval],feval=ev,callbacks=calls)
        pr=model.predict(ff,num_threads=a.jobs)
        vpred[vix[rr],st]=anc+pr*(vs[rr] if a.style=='vol' else 1.)
        fn=f'/work/{a.tag}_{g}.txt'
        model.save_model(fn+'.tmp');os.replace(fn+'.tmp',fn)
        print('done group',g,model.best_iteration,'sec',time.time()-t0,flush=True)
        del F,P,Y,R,D,feat,ff,dtrain,dval
    np.save(f'/work/{a.tag}_valpred.npy',vpred)
    q=np.stack([np.exp(VP[:,1])*VR[:,None],np.exp(VP[:,22])*VR[:,None],np.exp(vpred)*VR[:,None]])
    print_scores(q,np.exp(VY)*VR[:,None],VH,VD,VAL)
if __name__=='__main__':train()
