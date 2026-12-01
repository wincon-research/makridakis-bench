from common import *
from local import features, LOCAL_NAMES
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
Q=64
BS_KEEP=np.arange(len(LOCAL_NAMES))
def feat(y,h,m,f,c):
 ff,x,z,s,b,scl,pos,noi=features(np.asarray(y,dtype=np.float64),h,m,f,c,len(y),0)
 ff=np.concatenate((ff[:11],ff[14:])).astype('f')
 mask=(np.arange(Q)>=max(0,Q-len(x))).astype('f')
 idx=np.maximum(0,len(x)-Q+np.arange(Q))
 xi=x[idx]; zi=z[idx]; ss=s[idx%m]; dx=np.diff(x,prepend=x[0])[idx]
 yn=np.stack([xi,zi,ss,dx,mask],axis=0).astype('f')
 return ff,yn,b[BS_KEEP].astype('f'),scl,pos,noi
def make_row(r, stride=1):
 f=FREQS.index(r['frequency']); c=CATS.index(r['category']); m=r['season_length']; h=r['horizon']
 y=np.array(r['y'],float); n=len(y)
 ep=np.array(sorted(set(range(1,n+1,stride)) | set(range(max(1,n-3*h-1),n+1))),dtype=np.int32)
 X=[]; S=[]; B=[]; Y=[]; A=[]
 for t in ep:
  fe,se,bs,scl,pos,no=feat(y[:t],h,m,f,c)
  ft=y[t:t+h]/scl
  tf=np.log(np.maximum(ft,1.e-8)) if pos else np.arcsinh(ft)
  yy=np.full(h,np.nan,dtype='f'); yy[:len(tf)]=tf
  X.append(fe); S.append(se); B.append(bs.T.copy()); Y.append(yy); A.append([scl,pos,no])
 return f,ep,np.array(X),np.array(S),np.array(B),np.array(Y),np.array(A)
def build(rs,workers=3,stride=1):
 rt=partial(make_row,stride=stride)
 if workers==1: return [rt(r) for r in rs]
 with ProcessPoolExecutor(workers) as ex: return list(ex.map(rt,rs,chunksize=8))
def save(cls,dest='db'):
 for fi in range(4):
  grp=[(i,v) for i,v in enumerate(cls) if v[0]==fi]
  big=[np.concatenate([v[j] for i,v in grp]) for j in range(1,7)]
  big.append(np.repeat([i for i,v in grp],[len(v[1]) for i,v in grp]).astype(np.int32))
  np.savez(OUT/f'{dest}_{fi}.npz',ep=big[0],X=big[1],S=big[2],B=big[3],Y=big[4],A=big[5],idx=big[6])
  print(fi,[v.shape for v in big],flush=True)
def make_inference(rs):
 grp=[[] for _ in FREQS]
 for i,r in enumerate(rs):
  f=FREQS.index(r['frequency']) if r['frequency'] in FREQS else 3
  c=CATS.index(r['category']) if r['category'] in CATS else 5
  fe,se,b,scl,pos,no=feat(r['y'],r['horizon'],r['season_length'],f,c)
  grp[f].append((fe,se,b.T.copy(),[scl,pos,no],i,len(r['y'])))
 out=[]
 for g in grp:
  if len(g):
   X,S,B,A,idx,ep=map(np.array,zip(*g))
   out.append(dict(X=X,S=S,B=B,A=A,idx=idx,ep=ep))
  else:out.append(None)
 return out
def get_db(fi):
 with np.load(OUT/f'db_{fi}.npz') as d: return {k:d[k] for k in d}
def get_indices(db,rs,fold,minobs=4,partial=True,newest=0):
 idx,t,Y=db['idx'],db['ep'],db['Y']; h=Y.shape[1]
 tls=np.array([len(r['y']) for r in rs])[idx]; lval=np.maximum(1,tls-back(h,fold))
 sel=t==lval
 train=(t>=minobs)&(t<=lval-(1 if partial else h))
 msk=np.arange(1,h+1)[None,:]<=lval[:,None]-t[:,None]
 return train,sel,msk,lval
if __name__=='__main__':
 import sys
 rs=read()
 fe=feat(rs[0]['y'],8,4,1,3)
 print([x.shape if hasattr(x,'shape') else x for x in fe],flush=True)
 save(build(rs,int(sys.argv[1]) if len(sys.argv)>1 else 2))
