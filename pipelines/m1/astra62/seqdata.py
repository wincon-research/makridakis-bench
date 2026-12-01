import numpy as np,os
from numba import njit
from experts import seasonal
from features import slope
from common import split,cat
@njit(cache=True)
def window(y,m,h,c,mode):
 n=len(y);scl0=max(1e-12,np.median(y[-min(n,2*m+4):]));x=np.log(np.maximum(y,1e-12)/scl0) if mode==0 else (y/scl0-1.)
 nlag=64;t=np.arange(n)
 seas,snew=seasonal(x,m);z=x-seas[t%m]
 dif=np.diff(z) if n>1 else np.zeros(1)
 last=z[-min(n,3):].mean()
 scale=.002+.69*np.mean(np.abs(dif))+.22*np.std(z[-min(n,2*h):])+.1*abs(slope(z))*h
 # 3 horizon context and long tail
 arr=np.zeros((4,nlag))
 for j in range(nlag):
  lag=j if j<32 else int(32+(j-32)*max(1.,h/5.))
  idx=max(0,n-1-lag)
  arr[0,nlag-1-j]=(z[idx]-last)/scale
  arr[1,nlag-1-j]=(x[idx]-last)/scale
  arr[2,nlag-1-j]=(z[idx]-z[max(0,idx-1)])/scale
  arr[3,nlag-1-j]=1*(n-1-lag>=0)
 ctx=np.zeros(28);ctx[c]=1.;ctx[7]=m==1;ctx[8]=m==4;ctx[9]=m==12
 for j,val in enumerate((np.log(n)/4,np.log(scale)/3,np.log(scl0)/9, np.std(z)/scale,np.mean(np.abs(dif))/scale,
                          np.mean(dif==0),slope(z)*h/scale,np.std(seas)/scale,np.mean(np.abs(dif[-min(n-1,h):]))/scale if n>1 else 0.,
                          np.log(max(1.e-5,np.min(y)/scl0)),np.log(max(1.e-5,np.max(y)/scl0)),(np.mean(z)-last)/scale,np.sin(2*np.pi*n/m),np.cos(2*np.pi*n/m))):
  ctx[j+10]=val
 U=np.zeros((h,14));anc=np.zeros(h)
 for j in range(h):
  ph=(n+j)%m;anc[j]=last+seas[ph]
  for k,val in enumerate(((j+1)/h,np.sin(2*np.pi*ph/m),np.cos(2*np.pi*ph/m),seas[ph]/scale,snew[ph]/scale)):
   U[j,k]=val
  for k in range(4):
   idx=max(0,n+j-((j//m)+1+k)*m)
   U[j,5+k]=(x[idx]-last)/scale;U[j,9+k]=(z[idx]-last)/scale
 return np.clip(arr,-18.,18.),np.clip(ctx,-12.,12.),np.clip(U,-15.,15.),anc,scale,scl0
def seqbuild(rs,fold,train,mode):
 V=[];H=max(r['horizon'] for r in rs)
 for i,r in enumerate(rs):
  n=split(r,fold);m=r['season_length'];h=r['horizon'];y=np.array(r['y'],float);c=cat(r);start=min(n-1,max(4,m))
  if train and n<5:continue
  for t in (range(start,n) if train else [n]):
   x,f,u,a,s,b=window(y[:t],m,h,c,mode);v=y[t:min(n if train else len(y),t+h)]/b;d=np.full(H,np.nan)
   q=np.log(np.maximum(v,1e-12)) if mode==0 else (v-1.)
   d[:len(v)]=(q-a[:len(v)])/s
   V.append((x,f,np.pad(u,((0,H-h),(0,0)),mode='edge'),np.pad(a,(0,H-h),mode='edge'),s,b,d,i,t,m))
 return [np.array(v,np.float32) for v in zip(*V)]
def seqds(fold,train,mode):
 from common import records
 p=f'/tmp/exp/seq{fold}_{train}_{mode}.npz'
 if not os.path.exists(p):
  ds=seqbuild(records(),fold,train,mode);np.savez(p,**dict(zip(['x','f','u','a','s','b','d','i','t','m'],ds)))
 with np.load(p) as z:return list(z.values())
if __name__=='__main__':
 import sys
 mode=int(sys.argv[1])
 for fold in (1,0,2):
  for train in (False,True):
   ds=seqds(fold,train,mode);print(fold,train,mode,ds[0].shape,flush=True)
