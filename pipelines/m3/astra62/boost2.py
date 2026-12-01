from dataset import *
from curve import view
from gpnet import reform
import sys,json,time
import lightgbm as lgb
from numba import njit
@njit(cache=True)
def feat2(y,h,m):
    n=len(y);a=max(abs(y[-1]),1e-4);v=np.arcsinh(y/(a*.075));anc=v[-1]
    summ=np.zeros(48)
    for j,w in enumerate((3,6,12,24,48,n)):
        sl=v[-min(w,n):]
        summ[j*6:j*6+6]=np.array([np.mean(sl)-anc,np.mean((sl<=anc)*1.),np.std(sl),sl[0]-anc,np.mean(np.maximum(0.,np.diff(sl))) if len(sl)>1 else 0.,np.median(sl)-anc])
    summ[36:42]=np.array([np.log(a),np.log(max(abs(y[0]),.01)),np.log(np.mean(np.abs(y))+.01),np.log(np.median(np.abs(y))+.01),np.log(np.max(np.abs(y))+.01),np.log(np.min(np.abs(y))+.01)])
    summ[42]=np.mean((np.diff(v)>0)*1.) if n>1 else 0.
    if n>=3:
        d=np.diff(v);summ[43]=np.mean((d[1:]*d[:-1]>0)*1.);summ[44]=np.mean(np.abs(d))/max(1e-5,np.std(d));summ[45]=np.std(d[-min(h,len(d)):])/max(.001,np.std(d));summ[46]=len(np.unique(d))/len(d)
    summ[47]=np.log(np.mean(np.abs(y[-min(h,n):]))+.01)
    return summ
def rows2(rs,d,kind,seed=123,power=.4,tgt=0,frac=.34):
    X,P,Y,S,A,W=d;training=kind!='val'
    rng=np.random.default_rng(seed)
    mask=np.isfinite(Y) if training else np.arange(18)[None,:]<X[:,1,None]
    if training:mask &= rng.random(Y.shape)<frac
    i,k=np.where(mask);x=X[i];s=S[i];p=P[i,k];h=x[:,1]
    # standardized and absolute phase residuals, richer original-scale statistics
    ph=np.zeros((len(i),12),np.float32);summ=np.zeros((len(X),48),np.float32);ptr=0;pos=0
    off=np.searchsorted(i,np.arange(len(X)+1))
    for r in reform(rs,kind):
        yr=r['y'];n=len(yr)
        for t in list(range(n-1,2,-2))[::-1] if training else [n]:
            y=yr[:t];_,f=view(y,r['season_length'],r['horizon'],S[pos])
            lo,hi=off[pos],off[pos+1];ph[lo:hi]=f[k[lo:hi]];summ[pos]=feat2(y,r['horizon'],r['season_length']);pos+=1
    assert pos==len(X)
    choose=[0,1,3,4,5,6,7,9,10,11,12,14,15,16,18,19,21,25,26,29,34,36,38,40,43]
    base=np.mean(p[:,[3,4,12,26,34,43]],1)
    if tgt==1:base=p[:,25]
    if tgt==2:base[:]=0
    if tgt==3:base=np.mean(p[:,[3,25,36,14]],1)
    feat=np.column_stack([x,summ[i],ph,p[:,choose],p[:,choose]/s[:,None],k+1,(k+1)/h])
    pow_s=s**power
    yy=(Y[i,k]-base)/pow_s
    return np.ascontiguousarray(feat,dtype=np.float32), yy.clip(-12,12),W[i]/np.sqrt(h),i,k,base
def pred2(rs,d,model,num,power,tgt,rows=None):
    x,y,w,i,k,b=rows if rows is not None else rows2(rs,d,'val',power=power,tgt=tgt)
    X,P,Y,S,A,W=d
    z=model.predict(x,num_iteration=num,num_threads=2)*S[i]**power+b
    p=np.full((len(X),18),np.nan);p[i,k]=np.sinh((X[i,82]+z).clip(-6.5,6.5))*.075*A[i]
    return p
def train(fold,tag,power=.45,tgt=0,leaves=24,iters=420,reverse=.12,agg=.3,seed=79,alpha=.3,fw=.3,lr=.04,obj='regression_l1',thread=3,frac=.32):
    rs=load();vs=split(rs,fold);rows=[]
    for kind,pw in [('tr',1.),('agg',agg),('rev',reverse)]:
        if pw>0:
            d=data(rs,fold,kind)
            x,y,w,i,k,b=rows2(vs,d,kind,seed,power,tgt,frac if kind=='tr' else frac*.75)
            # relative emphasis small vs large-scale series
            ww=w*d[3][i]**alpha*np.where(d[0][i,3]==0.,1.65,1.)
            rows.append((x,y,ww*pw));del d
    x,y,wt=[np.concatenate(t) for t in zip(*rows)];del rows
    params=dict(objective=obj,learning_rate=lr,num_leaves=leaves,min_data_in_leaf=140,
                lambda_l2=3.,feature_fraction=.75,bagging_fraction=.80,bagging_freq=2,max_bin=95,num_threads=thread,
                verbosity=-1,force_col_wise=True,seed=seed)
    print(tag,x.shape,time.ctime(),flush=True);ds=lgb.Dataset(x,y,weight=wt/wt.mean());model=lgb.train(params,ds,num_boost_round=iters)
    vd=data(rs,fold,'val');vr=rows2(vs,vd,'val',power=power,tgt=tgt)
    for n in [iters//2,iters] if fold else [iters]:
        p=pred2(vs,vd,model,n,power,tgt,vr)
        print(tag,fold,n,scores(rs,p,fold) if fold else '',flush=True)
        if fold:np.save(f'dev/{tag}_{fold}_{n}.npy',p)
    model.save_model(f'models/{tag}_{fold}.txt')
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],**(json.loads(sys.argv[3]) if len(sys.argv)>3 else {}))
