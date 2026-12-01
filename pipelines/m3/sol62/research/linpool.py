from common import *
from dataset import get_db,get_indices,Q
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter1d
import argparse
# Smooth, low-capacity direct residual model with hierarchical coefficients.
LBASE=[4,5,7,10,14,15,19,22,23,26,29,33,37]
def design(db,h):
 x=db['X'];s=db['S'];b=db['B'];a=db['A']
 n=len(x); t=np.arange(1,h+1,dtype='f')
 m=x[:,3].round().astype(int)
 amp=(.04+.9*a[:,2]).clip(.04,1.8)**.72
 base=b[:,:,LBASE].mean(2)
 bass=base[:,:,None]
 lev=np.mean(s[:,1,-3:],-1)
 tr=(base[:,-1]-base[:,0])/max(1,h-1)
 s0=(np.clip(x[:,6],0,1))*.8
 lz=s[:,:,np.maximum(0,Q-m[:,None]+((t[None,:].astype(int)-1)%m[:,None]))].transpose(2,3,1,0) if False else None
 ld=[]; lvalid=[]
 for j in range(4):
  g=Q-(j+1)*m[:,None]+((t[None,:].astype(int)-1)%m[:,None])
  vv=s[np.arange(n)[:,None],0,np.maximum(0,g)]-s[np.arange(n)[:,None],1,np.maximum(0,g)]
  lvalid.append((g>=0)&(g>=Q-x[:,2:3]))
  ld.append(np.where(lvalid[-1],vv,0))
 l0=ld[0]
 raw=[]
 for name in (2,3,4,5,6,7,8,9,11,12,13,14,15,16,17,18,19,20,21,22,25,26,27,28,30,31,32,33,34,35,36,37):
  raw.append((b[:,:,name]-base)/amp[:,None])
 for lag in [1,2,3,4,5,8,12,16,24,36]:
  lv=np.mean(s[:,1,-min(lag,Q):],-1)
  lagtr=(np.mean(s[:,1,-min(lag,Q):],-1)-np.mean(s[:,1,-min(2*lag,Q):-min(lag,Q)],-1))/max(1,lag)
  raw.append(np.ones_like(base)*(lv-lev)[:,None]/amp[:,None])
  raw.append((t[None,:]/h)*np.ones_like(base)*(lagtr*h)[:,None]/amp[:,None])
 for j, d in enumerate(ld):
  raw.append((d*lvalid[j])/amp[:,None])
  raw.append((d*lvalid[j])/amp[:,None]*(1-s0[:,None]))
 raw=np.clip(np.stack(raw,-1),-4,4)
 e1=np.clip(np.log(.03+a[:,2])+2.2,-2,2)
 e2=(np.tanh(1.7*tr*h/(amp+.002)))
 e3=np.tanh(x[:,4]-8.2)
 e4=np.tanh((x[:,2]/max(h,1)-3.)*.38)
 feat=np.stack([1+e1*0.,e1,e2,e3,e4,np.sqrt(s0),np.tanh(s[:,0,-1]/amp),np.tanh((x[:,7]+x[:,8])*1.4)],-1)
 u=(t/h)**.5
 g=np.stack([np.ones_like(u),u, u*u],-1)
 bx=np.stack([raw,raw*(e1[:,None,None]*.6),raw*((s0[:,None,None]-.5)*.85)],-1).reshape(n,h,-1)
 xx=(feat[:,None,:,None]*g[None,:,None,:]).reshape(n,h,-1)
 # Large arrays in float32; sequential solve group-wise.
 return base,amp,np.concatenate([xx,bx],axis=-1,dtype='f')
def solve(x,y,w,prior,l2):
 # Convex pseudo-Huber loss, optimized by IRLS.
 w=w/(w.sum()+1e-15); z=prior.copy()
 for t in range(8):
  dif=(x@z-y)
  dt=w/np.maximum(.065,np.sqrt(dif*dif+.018))
  WX=(x*dt[:,None])
  cov=x.T@WX
  cov.flat[::len(z)+1]+=l2
  no=np.linalg.solve(cov, WX.T@y+l2*prior)
  z=.20*z+.8*no
 return z
def fit_d(d,rs,fold,decay,l2):
 h=d['Y'].shape[1]; tr,te,mask,T=get_indices(d,rs,fold)
 tr=tr & ((d['idx']+d['ep'])%2==0)
 if h>=16:
  tr=tr & ((d['idx']+d['ep'])%3!=0)
 sub=tr|te
 tr=tr[sub];te=te[sub];mask=mask[sub];T=T[sub]
 d={k:v[sub] for k,v in d.items()}
 base,amp,x=design(d,h)
 cnt=np.minimum(T-d['ep'],h)
 w=(np.maximum(T-4,1)**(-.52))*(.35+.65*np.exp(-decay*(T-d['ep'])))
 w=w*amp**.68/np.maximum(cnt,1)**.76
 i,j=np.nonzero(tr[:,None]&mask&np.isfinite(d['Y']))
 foldtr=np.clip((d['Y'][i,j]-base[i,j])/amp[i],-6,6)
 ax=x[i,j]; co=solve(ax,foldtr,w[i],np.zeros(ax.shape[-1],dtype='f'),l2)
 out=[co]
 pp=x[te]@co
 for c in range(6):
  msk=(d['X'][i,1]==c)
  if msk.sum()>1400:
   cc=solve(ax[msk],foldtr[msk],w[i][msk],co, l2*(1+4000/msk.sum())*2.0)
  else:cc=co
  out.append(cc)
  ix=d['X'][te,1]==c
  pp[ix]=x[te][ix]@cc
 logp=base[te]+pp*amp[te,None]
 ans=d['A'][te,:1]*np.where(d['A'][te,1:2]>0,np.exp(np.clip(logp,-8,7)),np.sinh(np.clip(logp,-8,7)))
 return d['idx'][te],ans,np.array(out)
def main():
 import sys
 rs=read(); tag=sys.argv[1]; decay=float(sys.argv[2]); lam=float(sys.argv[3]); fs=list(map(int,sys.argv[4].split(',')))
 for f in fs:
  pp=np.full((len(rs),18),np.nan); coefs={}
  for fi in range(4):
   ids,ans,co=fit_d(get_db(fi),rs,f,decay,lam);pp[ids,:ans.shape[1]]=ans; coefs[str(fi)]=co
   if f:
    print(f,fi,errors(pp[ids],truth(rs,f)[ids]).mean(),flush=True)
  np.save(OUT/f'{tag}_{f}.npy',pp)
  if not f: np.savez(OUT/f'{tag}.npz',**coefs)
  if f:print(f,tag,report(pp,truth(rs,f),rs),flush=True)
if __name__=='__main__': main()
