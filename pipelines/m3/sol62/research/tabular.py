import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from common import *
from dataset import get_db,get_indices,Q
import lightgbm as lgb
import argparse,time
TKEEP=(2,3,4,5,6,7,8,9,10,11,12,14,15,16,17,18,19,20,21,22,23,25,26,28,30,31,32,33,34,35,36,37)
def anch(B):
 return B[...,29]*.30+B[...,22]*.08+B[...,5]*.26+B[...,19]*.10+B[...,26]*.12+B[...,4]*.14

def join_features(db,i,k,h,ver='A'):
 x=db['X'][i]; s=db['S']; b=db['B']; a=db['A'][i]
 fi=x[:,0];m=np.rint(x[:,3]).astype(int); h0=(k+1)/h
 bs=b[i,k]; bb=b[i,0]; bf=b[i,-1]
 vv=(k%m); c=(k//m)
 l=[]
 for j in range(4):
  lv=Q-m+vv-j*m
  pos=np.maximum(lv,0)
  vals=s[i,0,pos]; vv0=s[i,1,pos]
  nd=(s[i,4,pos]>0)&(lv>=0)
  l.extend([np.where(nd,vals,np.nan),np.where(nd,vv0,np.nan),np.where(nd,vals-vv0,np.nan)])
 l=np.array(l).T
 anchors=anch(bs)
 amp=(.065+a[:,2]*.75).clip(.065,1.6)**.65
 if ver in ('B','D'):
  xsel=np.arange(x.shape[1])
 else:
  xsel=np.array([j for j in range(x.shape[1]) if (j<11 or j>=211 or (j-11)%10 in (0,2,3,4,5,8)) and j not in (0,3,9,10)])
 if ver=='Tr':
  xsel=np.array([j for j in xsel if j<240 or j>=262])
 vals=[x[:,xsel],
  ((bs[:,TKEEP]-anchors[:,None])/amp[:,None]).astype('f'),
  ((bf[:,TKEEP[3:25:2]]-bb[:,TKEEP[3:25:2]])/amp[:,None]).astype('f'),
  l,
  np.column_stack((k,k/m,h0,vv,c,np.sin(2*np.pi*vv/m),np.cos(2*np.pi*vv/m), anchors,
                   anchors/amp, l[:,0]-l[:,3], np.nan_to_num(l[:,3]-l[:,6]), np.nan_to_num(l[:,6]-l[:,9]), 
                   bs[:,3]-bs[:,2],bs[:,26]-bs[:,34],bs[:,15]-bs[:,5],bb[:,23],bf[:,23]-bb[:,23]))]
 if ver=='Tr':
  # Causal scale/shape contrasts, keeping feature count low.
  recent=[]; levels=[]
  for w in (2,4,8,16,32):
   sz=db['S'][i,1,-w:]
   mk=db['S'][i,4,-w:]
   mu=np.sum(sz*mk,axis=1)/np.maximum(1,mk.sum(1))
   dv=np.sqrt(np.sum((sz-mu[:,None])**2*mk,axis=1)/np.maximum(1,mk.sum(1)))
   levels.append(mu)
   recent.extend(((mu-anchors)/amp, dv/amp))
  for j in range(4):
   recent.append((levels[j]-levels[j+1])/amp)
  vals.append(np.column_stack(recent))
 return np.concatenate(vals,axis=1,dtype='f'),anchors,amp
def pred_points(model,d,niters,ver='A',threads=2):
 h=d['B'].shape[1]; k=np.tile(np.arange(h),len(d['X']));i=np.repeat(np.arange(len(d['X'])),h)
 x,b,a=join_features(d,i,k,h,ver)
 out=[]
 for nit in niters:
  zz=model.predict(x,num_iteration=nit,num_threads=threads)
  pp=(b+zz*a).reshape(-1,h).clip(-8,7)
  out.append(pp)
 return out
def unpack(p,d,rs):
 pred=np.full((len(rs),max(r['horizon'] for r in rs)),np.nan); p=np.where(d['A'][:,1:2]>0,np.exp(p),np.sinh(p)); pred[d['idx'],:p.shape[1]]=p*d['A'][:,:1]
 return pred
def fit_all(rs,args):
 rounds=sorted(set([int(v) for v in args.checks.split(',') if int(v)<=args.rounds]+[args.rounds]))
 for fold in map(int,args.folds.split(',')):
  out={k:[] for k in rounds}
  for fi in map(int,args.freqs.split(',')):
   rt=time.time(); d=get_db(fi); t=d['ep']; h=d['B'].shape[1]
   it,iv,msk,T=get_indices(d,rs,fold)
   rec=T-t
   # Sample sliding origins more densely in the recent segment and in short series.
   stride=args.stride if fi==2 else max(1,args.stride-1)
   tr=it & ( ((d['idx']+t)%stride==0) | (rec<=max(3,h//2)) )
   if args.ver=='B':
    tr=tr & ((rec<=max(24,h*3)) | (d['ep']%4==0))
   ok=(tr[:,None]&msk)&np.isfinite(d['Y'])
   if args.ver=='Tr':
    j=np.arange(h)
    mask2=((d['idx'][:,None]+d['ep'][:,None]+j[None,:])%(2 if h<12 else 3)==0)
    i,k=np.nonzero(ok&(mask2 | (j[None,:]==0)))
    sig=max(1.15,h*.13)
    res=np.where(ok,d['Y']-anch(d['B']),0)
    kernel=np.exp(-.5*((j[:,None]-j[None,:])/sig)**2)
    smooth=np.sum(res[i,:]*kernel[k,:],axis=-1)/np.maximum(1e-6,np.sum(ok[i,:]*kernel[k,:],axis=-1))
    y=anch(d['B'][i,k])+.70*smooth+.30*res[i,k]
   else:
    i,k=np.nonzero(ok)
    y=d['Y'][i,k]
   x,b,a=join_features(d,i,k,h,args.ver)
   w=(np.maximum(3,T[i]-4)**(-.53))*(.48+.52*np.exp(-.05*rec[i]))
   w=w/np.maximum(1,np.minimum(rec[i],h))**.63
   if args.ver in ('B','D','Tr'):
    w=w*(.40+.60*np.exp(-.093*rec[i]))
   weight=w*a**.55
   if args.ver=='C':
    weight=w*a**.87
   dy=(y-b)/a
   dy=dy.clip(-6,6)
   dat=lgb.Dataset(x,dy,weight=weight/weight.mean())
   params=dict(objective=args.objective,learning_rate=args.lr,num_leaves=args.leaves, min_data_in_leaf=args.minleaf,
       verbosity=-1,num_threads=args.threads,force_col_wise=True,feature_fraction=args.ff,
       max_bin=args.bins,bagging_fraction=.85,bagging_freq=1,seed=args.seed,lambda_l2=args.l2,deterministic=True,
       min_data_in_bin=5)
   if args.objective=='huber':params.update(alpha=args.alpha)
   print('train',fold,fi,x.shape,'prep',round(time.time()-rt,2),flush=True)
   model=lgb.train(params,dat,num_boost_round=args.rounds)
   vd={k:v[iv] for k,v in d.items()}
   ps=pred_points(model,vd,rounds,args.ver,args.threads)
   yy=truth(rs,fold)
   for nit,p in zip(rounds,ps):
    p=unpack(p,vd,rs);out[nit].append(p)
    ids=vd['idx']
    if fold: print('eval',fold,fi,nit,round(errors(p[ids],yy[ids]).mean(),5),'sec',round(time.time()-rt,1),flush=True)
   if fold==0:
    model.save_model(str(OUT/f'{args.name}_{fi}.txt'))
  for nit,z in out.items():
   pp=np.full_like(z[0],np.nan)
   for p in z: pp=np.where(np.isfinite(p),p,pp)
   np.save(OUT/f'{args.name}r{nit}_{fold}.npy',pp)
   if fold:print('full',fold,nit,report(np.where(np.isfinite(pp),pp,yy),yy,rs),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--name',default='gbA')
 p.add_argument('--ver',default='A')
 p.add_argument('--folds',default='1,2,5')
 p.add_argument('--freqs',default='0,1,2,3')
 p.add_argument('--seed',type=int,default=14291)
 p.add_argument('--leaves',type=int,default=24)
 p.add_argument('--minleaf',type=int,default=89)
 p.add_argument('--rounds',type=int,default=320)
 p.add_argument('--checks',default='40,80,140,220,320')
 p.add_argument('--lr',type=float,default=.043)
 p.add_argument('--ff',type=float,default=.70)
 p.add_argument('--bins',type=int,default=63)
 p.add_argument('--threads',type=int,default=3)
 p.add_argument('--stride',type=int,default=3)
 p.add_argument('--l2',type=float,default=2.)
 p.add_argument('--alpha',type=float,default=.7)
 p.add_argument('--objective',default='regression_l1')
 args=p.parse_args(); fit_all(read(),args)
