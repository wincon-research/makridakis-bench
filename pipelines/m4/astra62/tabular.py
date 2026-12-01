import os,numpy as np,lightgbm as lgb
from numba import njit,prange,set_num_threads
from stats import stat_one,ols
from data import cached
ROOT=os.path.dirname(os.path.abspath(__file__))
@njit(cache=True)
def features(y,h,s,cat,steps):
    n=len(y);last=y[-1];fc,ff=stat_one(y,h,s);d=np.diff(y)
    sd=np.mean(np.abs(y[s:]-y[:-s])) if n>s else np.mean(np.abs(d))
    sig=.4*np.mean(np.abs(d[-min(len(d),3*h):]))+.3*np.mean(np.abs(d))+.3*sd
    scale=max(sig*min(h**.5,3.),.002*abs(last),1e-5)
    base=.5*fc[9]+.2*fc[5]+.2*fc[8]+.1*fc[11]
    f=np.zeros(140,np.float32);i=0
    for v in (float(cat),float(n),last,np.mean(y),sd,sig,sig/(abs(last)+.01),sd/(sig+.0001),(np.mean(y)-last)/scale,np.std(y)/scale, np.mean(d==0), np.mean(np.abs(y-np.round(y))<.002),np.min(y)/(np.max(y)+.01)):
        f[i]=v;i+=1
    for j in range(12):
        f[i]=ff[j] if j in (0,6,9,10,11) else ff[j]/scale;i+=1
    for k in (3,6,12,24,48,int(h*4),n):
        a=y[-min(k,n):];b=np.diff(a)
        for v in ((np.mean(a)-last)/scale,np.std(a)/scale,
                  ols(a,len(a))/scale,np.median(b)/scale,np.mean(np.abs(b))/scale,
                  np.mean(b>0),np.mean(b<0),np.sum((b[1:]-b.mean())*(b[:-1]-b.mean()))/(1e-8+np.sum((b-b.mean())**2))):
            f[i]=v;i+=1
    for lag in range(1,13):
        f[i]=(y[max(0,n-1-lag)]-last)/scale;i+=1
    for j in range(13):
        f[i]=(fc[j,-1]-last)/scale;i+=1
    X=np.zeros((len(steps),i+23),np.float32)
    for q,j in enumerate(steps):
        X[q,:i]=f[:i];X[q,i]=j+1;X[q,i+1]=(base[j]-last)/scale
        for k in range(13):X[q,i+2+k]=(fc[k,j]-base[j])/scale
        for k in range(4):
            ii=n-(1+k)*max(s,1)+(j%max(s,1));X[q,i+15+k]=(y[max(0,ii)]-base[j])/scale
        for k in range(3):
            m=max(1,s)
            ii=n-(1+k)*m+(j%m);jj=max(0,ii-m+1)
            X[q,i+19+k]=(np.mean(y[jj:max(jj+1,ii+1)])-base[j])/scale
        X[q,i+22]=np.mean(np.abs(d[-min(n-1,h):]))/scale
    return X,base[steps],scale,sd
@njit(cache=True,parallel=True)
def extract(y,starts,ends,idx,h,s,cats,steps,train):
    N=len(idx);K=steps.shape[1];nf=129 # inferred
    x0,_,_,_=features(y[starts[idx[0]]:starts[idx[0]]+ends[0]],h,s,cats[idx[0]],steps[0])
    X=np.zeros((N,K,x0.shape[1]),np.float32);Y=np.zeros((N,K),np.float32);W=Y.copy();B=Y.copy();S=np.zeros(N,np.float32)
    for i in prange(N):
        st=starts[idx[i]];e=st+ends[i]
        x,b,scale,sd=features(y[st:e],h,s,cats[idx[i]],steps[i])
        X[i]=x;B[i]=b;S[i]=scale
        if train:
            target=y[e+steps[i]]
            Y[i]=(target-b)/scale
            W[i]=scale*(1./(1.9*(sd+.0015*abs(y[e-1]))+.01)+1./(.14*(.5*target+.5*np.abs(b))+.01))
    return X.reshape(N*K,-1),Y.ravel(),W.ravel(),B,S
def make(d,idx,ends,steps,train):
    set_num_threads(min(4,int(os.environ.get('NUMBA_NUM_THREADS','4'))))
    return extract(d['y'].astype('float64'),np.r_[0,np.cumsum(d['lens'])[:-1]],ends,idx,d['h'],d['s'],d['cats'],steps,train)
def tabpredict(d,model,off=0):
    n=len(d['lens']);h=d['h'];m=lgb.Booster(model_file=os.path.join(ROOT,model)) if isinstance(model,str) else model
    res=[]
    for idx in np.array_split(np.arange(n),max(1,(n*h)//60000)):
        X,_,_,B,S=make(d,idx,d['lens'][idx]-off,np.tile(np.arange(h),(len(idx),1)),False)
        pr=m.predict(X,num_threads=4).reshape(len(idx),h)*S[:,None]+B;res.append(pr)
    return np.concatenate(res)
def train(g,full,rounds,seed):
    from evalmodels import evaluate,get
    d=cached(g);h,s=d['h'],d['s'];N=len(d['lens']);rng=np.random.RandomState(seed);off=0 if full else h
    K=min(4,h);rep=max(6,min(240,190000//N));idx=np.tile(np.arange(N),rep);em=d['lens'][idx]-off-h
    idx=idx[em>=4];em=d['lens'][idx]-off-h;r=rng.rand(len(idx));e=em-(rng.rand(len(idx))*np.where(r<.6,np.minimum(em-3,h*4+1),em-3)).astype(int)
    steps=(np.arange(K)[None,:]+rng.rand(len(idx),K))*h/K;steps=steps.astype(int)
    print(g,'Generating',len(idx),flush=True);X,Y,W,_,_=make(d,idx,e,steps,True)
    params=dict(objective='regression_l1',num_leaves=63,learning_rate=.055,feature_fraction=.84,bagging_fraction=.84,bagging_freq=1,min_data_in_leaf=160,num_threads=4,verbosity=-1,force_col_wise=True,max_bin=127,seed=seed)
    print(g,'Fitting',X.shape,flush=True)
    ds=lgb.Dataset(X,np.clip(Y,-80,80),weight=W.clip(.05,15));m=lgb.train(params,ds,num_boost_round=rounds)
    tag=f'{g}_tab_{seed}'+('_full' if full else '')
    m.save_model('models/'+tag+'.txt')
    if not full:
        pr=tabpredict(d,m,h);np.save('/tmp/research/'+tag+'.npy',pr);print(g,evaluate(get(g)[0],pr,get(g)[1]),flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--groups',nargs='+',default=['YEARLY','MONTHLY','QUARTERLY','WEEKLY','HOURLY','DAILY']);p.add_argument('--rounds',type=int,default=480);p.add_argument('--full',action='store_true');p.add_argument('--seed',type=int,default=123);a=p.parse_args()
    for g in a.groups:train(g,a.full,a.rounds,a.seed)
