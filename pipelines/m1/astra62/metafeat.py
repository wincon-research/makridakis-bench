import numpy as np,os
from numba import njit
from experts import localpred
from common import split,records
@njit(cache=True)
def metaseq(y,m,h,tmin):
 n=len(y)
 # summary statistics of STRICTLY past prequential errors
 K=48;B=4
 E=np.zeros((n-tmin+1,h,K));Z=np.zeros((len(E),K,B+2))
 st=np.zeros((K,B));count=np.zeros(B);err1=np.zeros(K)
 for jj in range(n-tmin+1):
  t=jj+tmin
  if jj>0:
   lr=np.log(max(1e-12,y[t-1]))
   for step in range(1,min(h,jj)+1):
    er=np.clip(lr-E[jj-step,step-1],-2.8,2.8)
    if step==1:
     st[:,0]+=np.abs(er);count[0]+=1;err1=er
    weight=1./min(jj,h)
    st[:,1]+=weight*np.abs(er);count[1]+=weight
    st[:,2]+=weight*er;count[2]+=weight
    st[:,3]+=weight*np.minimum(2.8,np.abs(np.expm1(-er)));count[3]+=weight
   for k in range(B):
    Z[jj,:,k]=st[:,k]/max(.001,count[k])
    decay=.965 if k!=0 else .945;st[:,k]*=decay;count[k]*=decay
   Z[jj,:,4]=err1;Z[jj,:,5]=min(1.,count[2]/h)
  E[jj]=localpred(y[:t],m,h)
 return E,Z
def makeset(rs,fold=0,train=False):
 from common import cat
 es=[];zs=[];H=max(r['horizon'] for r in rs)
 for r in rs:
  n=split(r,fold);m=r['season_length'];h=r['horizon'];tmin=min(n-1,max(4,m))
  if train and n<5:continue
  tmin=max(1,tmin);e,z=metaseq(np.array(r['y'][:n],dtype=float),m,h,tmin)
  if train:e=e[:-1];z=z[:-1]
  else:e=e[-1:];z=z[-1:]
  es.append(np.pad(e,((0,0),(0,H-h),(0,0)),mode='edge').astype('float32'));zs.append(z.astype('float32'))
 return np.concatenate(es),np.concatenate(zs)
def mzdata(fold,train):
 path=f'/tmp/exp/mz{fold}_{train}.npz'
 if not os.path.exists(path):
  e,z=makeset(records(),fold,train);np.savez(path,E=e,Z=z)
 with np.load(path) as f:return list(f.values())
if __name__=='__main__':
 import sys
 for fold in [int(x) for x in sys.argv[1:]]:
  for train in (False,True):
   print('start',fold,train,flush=True);e,z=mzdata(fold,train);print(e.shape,z.shape,flush=True)
def bothsets(rs):
 H=max(r['horizon'] for r in rs);ev=[];zv=[];et=[];zt=[]
 for r in rs:
  m=r['season_length'];h=r['horizon'];n=len(r['y']);start=max(1,min(n-1,max(4,m)))
  e,z=metaseq(np.array(r['y'],float),m,h,start);e=np.pad(e,((0,0),(0,H-h),(0,0)),mode='edge').astype('float32');z=z.astype('float32')
  ev.append(e[-1:]);zv.append(z[-1:])
  if n>=5:et.append(e[:-1]);zt.append(z[:-1])
 return [np.concatenate(ev),np.concatenate(zv)],[np.concatenate(et),np.concatenate(zt)]
