import json,sys,time,os
from dataset import *
import lightgbm as lgb
def to_rows(d,training,seed=1234,abslevel=0,tgt=0):
    X,P,Y,S,A,W=d
    rng=np.random.default_rng(seed)
    mask=np.isfinite(Y) if training else np.arange(18)[None,:]<X[:,1,None]
    if training:mask &= rng.random(Y.shape)<.37
    i,k=np.where(mask);x=X[i].copy();p=P[i,k];s=S[i];a=A[i]
    center=np.mean(p[:,[4,12,21,26,34,43]],axis=1)
    if tgt==1:center=p[:,3]
    if tgt==2:center*=0.
    # normalized indicators and expert offsets
    p=np.clip(p/s[:,None],-12,12)
    if not abslevel:x[:,81]=0
    step=(k+1)/x[:,1]
    xx=np.column_stack([x,p,(center/s).clip(-12,12),k+1,step])
    yy=(Y[i,k]-center)/s
    wt=W[i]*s**.25/np.sqrt(x[:,1])
    return np.ascontiguousarray(xx,dtype=np.float32),yy.clip(-15,15),wt,i,k,center
def infer_tab(d,booster,num,abslevel,tgt):
    X,P,Y,S,A,W=d
    x,y,w,i,k,c=to_rows(d,False,abslevel=abslevel,tgt=tgt)
    pred=np.full((len(X),18),np.nan)
    v=c+booster.predict(x,num_iteration=num,num_threads=2)*S[i]
    pred[i,k]=np.sinh((X[i,82]+v).clip(-6.5,6.5))*A[i]*.075
    return pred
def train(fold,tag,iterations=350,leaves=24,lr=.045,aug=1,reverse=.3,abslevel=0,tgt=0,obj='regression_l1',depth=-1,reg=3.,nthread=3):
    rs=load();sets=[]
    for typ,fw in [('tr',1),('agg',.4 if aug else 0),('rev',reverse)]:
        if fw>0:
            d=data(rs,fold,typ)
            rows=to_rows(d,True,abslevel=abslevel,tgt=tgt)
            sets.append((rows[0],rows[1],rows[2]*fw))
    x,y,w=[np.concatenate(t) for t in zip(*sets)];del sets
    params=dict(objective=obj,learning_rate=lr,num_leaves=leaves,min_data_in_leaf=170,
            lambda_l2=reg,feature_fraction=.8,bagging_fraction=.85,bagging_freq=3,max_depth=depth,
            max_bin=95,num_threads=nthread,verbosity=-1,force_col_wise=True,seed=123)
    dset=lgb.Dataset(x,y,weight=w/w.mean())
    print(tag,x.shape,time.ctime(),flush=True)
    booster=lgb.train(params,dset,num_boost_round=iterations)
    vd=data(rs,fold,'val')
    for n in [iterations//3,iterations*2//3,iterations] if fold else [iterations]:
        pp=infer_tab(vd,booster,n,abslevel,tgt)
        print(tag,fold,n,scores(rs,pp,fold) if fold else '',time.ctime(),flush=True)
        np.save(f'dev/{tag}_{fold}_{n}.npy',pp)
    booster.save_model(f'models/{tag}_{fold}.txt')
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],**(json.loads(sys.argv[3]) if len(sys.argv)>3 else {}))
