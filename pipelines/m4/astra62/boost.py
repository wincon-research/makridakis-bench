import numpy as np,os,lightgbm as lgb
from meta import datax,mkidx
from data import cached
ROOT=os.path.dirname(os.path.abspath(__file__))
def design(x,A,M,steps):
 n,h=len(x),A.shape[2];K=steps.shape[1];i=np.arange(n)[:,None]
 vals=A.transpose(0,2,1)[i,steps]
 base=.45*A[:,-1]+.18*A[:,0]+.15*A[:,5]+.12*A[:,-4]+.10*A[:,-3]
 b=base[i,steps]
 # Ridge of smooth expert trend vs sample realized seasonal shape
 X=np.concatenate([np.broadcast_to(x[:,None],(n,K,x.shape[1])),steps[:,:,None].astype('float32')+1,vals-b[:,:,None],b[:,:,None]],2)
 return X.reshape(n*K,-1),b
def train(g,full,rounds,seed):
 from evalmodels import evaluate,get
 rng=np.random.RandomState(seed);d=cached(g);n=d['lens'];N=len(n);h=d['h'];off=0 if full else h
 rep=min(460,max(8,290000//N));ii,e=mkidx(d,off,rep,seed)
 xs=[];ys=[];ws=[];K=min(3,h)
 print(g,'boost generating',len(e),flush=True)
 for ar in np.array_split(np.arange(len(e)),1+len(e)//10000):
    idx=ii[ar];x,A,m,y=datax(d,idx,e[ar],off);steps=((np.arange(K)[None]+rng.rand(len(ar),K))*m[:,3:4]/K).astype(int)
    xx,b=design(x,A,m,steps);t=y[np.arange(len(ar))[:,None],steps];tar=np.log(np.maximum(t,1e-5)/np.maximum(m[:,0:1],1e-5))/m[:,1:2]-b
    wt=m[:,1:2]*(np.sqrt(t*m[:,0:1])/(m[:,2:3]+.0015*m[:,0:1]+.001)/1.9+1/.14)
    xs.append(xx);ys.append(tar.reshape(-1));ws.append(wt.ravel())
 X=np.concatenate(xs);Y=np.concatenate(ys).clip(-80,80);W=np.concatenate(ws).clip(.05,18);del xs,ys,ws
 params=dict(num_leaves=47 if g=='YEARLY' else 95,objective='regression_l1',min_data_in_leaf=200,feature_fraction=.70,bagging_fraction=.82,bagging_freq=1,learning_rate=.045,num_threads=3,verbosity=-1,force_col_wise=True,max_bin=95,seed=seed)
 print(g,'boost fitting',X.shape,flush=True);m=lgb.train(params,lgb.Dataset(X,Y,weight=W),num_boost_round=rounds)
 tag=g+'_boost_'+str(seed)+('_full' if full else '');m.save_model('models/'+tag+'.txt')
 if not full:
    pr=boostpred(d,m,h);print(g,'boost',evaluate(get(g)[0],pr,get(g)[1]),flush=True);np.save('/tmp/research/'+tag+'.npy',pr)
def boostpred(d,m,off=0):
 m=lgb.Booster(model_file=os.path.join(ROOT,m)) if isinstance(m,str) else m
 n=d['lens'];h=d['h'];res=[]
 for idx in np.array_split(np.arange(len(n)),1+len(n)*h//40000):
    x,A,misc,_=datax(d,idx,n[idx]-off,off);X,b=design(x,A,misc,np.tile(np.arange(h),(len(idx),1)))
    pr=m.predict(X,num_threads=4).reshape(len(idx),h);res.append(misc[:,0:1]*np.exp(np.clip((pr+b)*misc[:,1:2],-3,3)))
 return np.concatenate(res)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--groups',nargs='+',default=['MONTHLY','YEARLY','QUARTERLY','WEEKLY','DAILY','HOURLY']);ap.add_argument('--seed',type=int,default=438);ap.add_argument('--rounds',type=int,default=640);ap.add_argument('--full',action='store_true');a=ap.parse_args()
 for g in a.groups:train(g,a.full,a.rounds,a.seed)
