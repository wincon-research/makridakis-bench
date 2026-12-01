import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from common import *
from dataset import get_db,get_indices,Q
import lightgbm as lgb
from tabular import anch
import time,argparse
def add_stats(s,w):
 v=s[:,1,-w:]; z=s[:,4,-w:];use=z.sum(1).clip(1)
 avg=(v*z).sum(1)/use
 sd=(np.sum(((v-avg[:,None])**2)*z,axis=1)/use)**.5
 at=np.arange(w,dtype='f')[None,:]
 tm=(at*z).sum(1)/use
 cen=at-tm[:,None]
 sl=(np.sum(cen*z*v,axis=1)/(np.sum(cen*cen*z,axis=1)+1e-3))
 return avg,sd,sl
def gjoin(db,i,k,h):
 b=db['B'];s=db['S'][i];x=db['X'][i];A=db['A'][i]
 bstep=b[i,k];b0=b[i,0];bend=b[i,-1]
 m=x[:,3].astype(int); f=x[:,0];c=x[:,1]
 w=np.clip(.065+A[:,2]*.74,.06,1.65)**.58
 bpred=anch(bstep); bp0=anch(b0);bph=anch(bend)
 amps=np.maximum(.03,w)
 ar=[f,c,x[:,2],np.log(x[:,2]+.001),x[:,2]/h,np.log(.05+w),m,m/h,np.ones_like(f)*h,x[:,4],
     (k+1)/h,k+1,(k%m)/m,k//m,np.sin(2*np.pi*(k%m)/m),np.cos(2*np.pi*(k%m)/m),
     x[:,6],x[:,7],x[:,8],bpred,bpred/w,(bph-bp0)/w]
 for j in [2,3,4,6,7,8,9,11,13,14,15,17,18,19,20,21,22,25,26,28,30,31,33,34,35,36]:
  ar.append((bstep[:,j]-bpred)/amps)
  if j in (3,4,7,11,13,15,18,19,22,26,28,33):
   ar.append((bend[:,j]-b0[:,j])/amps)
 windows=sorted(set([2,3,5,9,15,24,32,min(64,3*h)]))
 if len(windows)==7:windows.append(64)
 # Use a common count of windows with time measured in multiples of the horizon.
 windows=[2,3,max(4,int(np.ceil(.5*h))),max(6,h),min(32,max(12,int(round(1.70*h)))),min(52,3*h),min(64,4*h),64]
 stats=[add_stats(s,w0) for w0 in windows]
 for j,(av,dev,sl) in enumerate(stats):
  ar.extend([(av-bpred)/amps,dev/amps,sl*h/amps])
  if j>0:
   ar.append((stats[j-1][0]-av)/amps)
 rec0=(np.mean(s[:,1,-min(h,8):],axis=1))
 for ts in range(1,7):
  kw=min(64,max(ts,int(ts*h/4)))
  ar.append((s[:,1,-1]-s[:,1,-kw])/w)
  ar.append(s[:,4,-kw])
 for y in [0,1,2,3]:
  l=Q+(k%m)-(y+1)*m;mk=(l>=0)
  z0=np.clip(l,0,Q-1)
  t=np.arange(len(i))
  ok=(s[t,4,z0]>0)&mk
  ar.extend([np.where(ok,(s[t,0,z0]-bpred)/amps,np.nan),
             np.where(ok,(s[t,1,z0]-bpred)/amps,np.nan)])
 for ww in [1,3,7,12]:
  ar.append(np.mean(s[:,3,-ww:],axis=1)/amps)
 # History-global nonseasonal persistence and changes in residual scale.
 extra=x[:,252:304]
 for zz in (0,1,2,3,4,6,8,10,12,16,19,20,21,22,24,28,31,32,35,36,38,40,42,44,46,48,51):
  ar.append(extra[:,zz])
 X=np.stack(ar,-1).astype('f')
 return X,bpred,w
def gpred(model,d,nround,ths=2):
 h=d['B'].shape[1]; n=len(d['X'])
 ii=np.repeat(np.arange(n),h); kk=np.tile(np.arange(h),n)
 X,b,w=gjoin(d,ii,kk,h)
 p=(b+w*model.predict(X,num_iteration=nround,num_threads=ths)).reshape(n,h).clip(-8,7)
 return p
def fit(rs,args,fold):
 begin=time.time()
 cons=[];vals=[]
 for fi in range(4):
  d=get_db(fi);h=d['Y'].shape[1];tr,te,mask,T=get_indices(d,rs,fold)
  ep=d['ep']; delta=T-ep; dstr=(4 if fi==2 else 2)
  tr=tr & (((d['idx']+ep)%dstr==0) | (delta<=max(2,h//3)))
  mask=tr[:,None]&mask&np.isfinite(d['Y'])
  if fi in (1,2) or args.stride:
   pp=(np.arange(h)[None,:]+ep[:,None]+d['idx'][:,None])%(3 if fi==2 else 2)==0
   mask=mask & (pp | (np.arange(h)[None,:]==0))
  i,st=np.nonzero(mask)
  if args.domain:
   from gate import stat_style
   from sklearn.linear_model import LogisticRegression
   gx=np.flatnonzero(tr | (delta<=2)&(delta>=0))
   dd={k:v[gx] for k,v in d.items()}
   sx=stat_style(dd,h)[:,[0,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,18,19]]
   x1=np.column_stack((sx, np.eye(6)[d['X'][gx,1].astype(int)]))
   m0=np.median(x1,axis=0)
   sc0=np.maximum(.1,np.quantile(np.abs(x1-m0),.73,axis=0)+.07*np.std(x1,axis=0))
   x1=np.arcsinh(np.clip((x1-m0)/sc0,-12.,12.))
   label=(delta[gx]<=2)
   if label.sum()>55 and np.sum(~label)>300:
    reg=LogisticRegression(C=.008, class_weight='balanced',max_iter=80)
    reg.fit(x1,label)
    rw=np.exp(.64*np.clip(reg.decision_function(x1),-1.6,1.6))[np.searchsorted(gx,i)]
   else:rw=1.
  else:rw=1.
  x,b,w=gjoin(d,i,st,h); z=((d['Y'][i,st]-b)/w).clip(-6.,6.)
  rec=T[i]-ep[i]
  wt=(np.maximum(2,T[i]-4)**(-.48))*(.44+.56*np.exp(-.058*rec))*np.maximum(1,np.minimum(rec,h))**(-.61)
  wt=wt*rw
  if args.recent: wt=wt*(.38+.62*np.exp(-.102*rec))
  wt=wt/(np.mean(wt)+.0001)*w**.64
  cons.append([x,z,wt*(2.8 if fi==0 else 1.45 if fi==1 else 2.4 if fi==3 else 1.),w])
  vals.append({k:v[te] for k,v in d.items()})
 x,z,wt,amps=[np.concatenate(v) for v in zip(*cons)]
 cons.clear()
 pa=dict(objective='regression_l1',learning_rate=.06,num_leaves=27,min_data_in_leaf=120,max_bin=63,verbosity=-1,
  num_threads=args.threads,bagging_fraction=.90,bagging_freq=1,feature_fraction=.77,lambda_l2=3.,force_col_wise=True,deterministic=True,seed=3271)
 if args.fast:pa.update(num_leaves=20,min_data_in_leaf=95)
 if args.huber:pa.update(objective='huber',alpha=.62,learning_rate=.055,num_leaves=34,min_data_in_leaf=110)
 if args.extra:pa.update(extra_trees=True,extra_seed=1387,feature_fraction=.83)
 if args.smape>0:
  # Exact first derivative of smoothed sMAPE in log units and a nonnegative
  # curvature approximation for boosting. Residuals are relative to the local forecast.
  eps=args.smape+.025*amps
  aw=amps
  def obj(r,d):
   df=(r-d.get_label())*aw
   z2=np.sqrt(df*df+eps*eps)
   t=np.tanh(z2*.5)
   mc=d.get_weight()
   g=mc*aw*(1-t*t)*df/z2
   h=mc*(aw**2)*(1-t*t)*(.38+np.clip(eps*eps/(z2**3),0,5))
   return g,h
  wt=wt/(amps**.31+1e-9)
  pa.update(objective=obj,num_leaves=25,max_depth=7,learning_rate=.057)
 rounds=[55,100,160,args.rounds]; rounds=sorted(set([x for x in rounds if x<=args.rounds]))
 data=lgb.Dataset(x,z,weight=wt/wt.mean(),categorical_feature=[0,1])
 print('train',fold,x.shape,time.time()-begin,flush=True)
 b=lgb.train(pa,data,num_boost_round=args.rounds)
 ps=[np.full((len(rs),18),np.nan) for k in rounds]
 if args.special>0:
  ppS=np.full((len(rs),18),np.nan)
  adapters={}
  for cat in range(6):
   ii=x[:,1]==cat
   if ii.sum()<1200: continue
   q=lgb.Dataset(x[ii],z[ii],weight=wt[ii]/wt[ii].mean(),categorical_feature=[0,1])
   pa1=pa.copy();pa1.update(num_leaves=16,min_data_in_leaf=max(40,min(120,ii.sum()//200)),learning_rate=.035,lambda_l2=7.)
   adapters[cat]=lgb.train(pa1,q,num_boost_round=args.special,init_model=b)
   if fold==0:adapters[cat].save_model(OUT/f'{args.name}S_{cat}.txt')
 for d in vals:
  idx=d['idx'];h=d['B'].shape[1]
  if args.special>0:
   for cat in set(d['X'][:,1].astype(int)):
    ii=d['X'][:,1].astype(int)==cat
    sd={k:v[ii] for k,v in d.items()}
    m=adapters.get(cat,b)
    zp=gpred(m,sd,-1,args.threads)
    ppS[sd['idx'],:h]=sd['A'][:,:1]*np.exp(zp)
  for k,a in zip(rounds,ps):
   zout=gpred(b,d,k,args.threads)
   a[idx,:h]=d['A'][:,:1]*np.exp(zout)
 for k,p in zip(rounds,ps):
  if fold: print('eval',fold,k,report(p,truth(rs,fold),rs),time.time()-begin,flush=True)
  np.save(OUT/f'{args.name}r{k}_{fold}.npy',p)
 if args.special>0:
  if fold:print('special',fold,report(ppS,truth(rs,fold),rs),time.time()-begin,flush=True)
  np.save(OUT/f'{args.name}S_{fold}.npy',ppS)
 if fold==0:b.save_model(OUT/f'{args.name}.txt')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--name',default='gbG');p.add_argument('--folds',default='1,2,5,6,3,0');p.add_argument('--threads',type=int,default=2)
 p.add_argument('--rounds',type=int,default=220);p.add_argument('--stride',action='store_true');p.add_argument('--fast',action='store_true')
 p.add_argument('--smape',type=float,default=0.);p.add_argument('--domain',action='store_true');p.add_argument('--huber',action='store_true');p.add_argument('--recent',action='store_true');p.add_argument('--extra',action='store_true');p.add_argument('--special',type=int,default=0)
 ar=p.parse_args();rs=read()
 for f in map(int,ar.folds.split(',')):fit(rs,ar,f)
