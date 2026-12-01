import numpy as np
from common import *
from features import wquant

def prototype(ds,ez):
 F,U,A,D,S,I,T=ds;E,Z=ez
 # stable structured baseline, predict weighted log response displacement 
 B=E[:,:,[1,2,4,7,11,13,14,25,26,31,35,37,38]].mean(-1)
 V=np.clip((E-B[:,:,None])/S[:,None,None],-12,12)
 # direct predictors designed to be smooth and well-conditioned for local linear fit
 FX=np.concatenate([V[:,:,[0,1,2,4,7,8,10,11,13,14,15,16,17,19,22,25,26,35,37,38,40]],U[:,:,[0,2,3,4,6,12,13]]],axis=-1)
 y=(D+A-B)/S[:,None];zz=Z[:,:,1].mean(axis=1)/S
 # feature distance: metadata/scale, relative trend, ACF, seasonal strength; compressed hist
 F1=np.concatenate([F[:,:7]*1.4,F[:,10:14]*np.array([1,1,.6,1.]),np.log1p(np.maximum(0,F[:,14:17]))*.7,
                    F[:,17:18]*1.8,np.log1p(np.maximum(0,F[:,18:21]))*.5,
                    F[:,[22,25,28,31,34,37,40]]*.8,F[:,[114,115]]*1.5, np.log1p(zz)[:,None]*.6],axis=1)
 F2=np.concatenate([F[:,[21,24,27,30,33,36,39]]*.25,F[:,42:54]*.14,F[:,78:90]*.11,
                    np.clip(Z[:,[1,2,10,13,14,19],2]/S[:,None],-6,6)*.16],axis=1)
 return [a.astype('float32',copy=False) for a in (B,FX,y,F1,F2)]
def localreg(rs,td,vd,te,ve,version=0):
 b,f,y,c,d=prototype(td,te);bb,ff,yy,cc,dd=prototype(vd,ve);S=td[4];I=td[5].astype(int);T=td[6];vs=vd[4];n=len(rs)
 hs=np.array([r['horizon'] for r in rs]);m=np.array([r['season_length'] for r in rs]);H=ff.shape[1]
 out=np.tile(bb[:,:,None],(1,1,4));iters=2
 # similarities and local regression on training windows; infer locally from input, never fitted to held out data
 for mi in set(m):
  ii=np.where(m[I]==mi)[0];js=np.where(m==mi)[0]
  X=c[ii];Z=d[ii];ng=len(ii);D1=np.maximum(0,(X**2).sum(-1)[None,:]+(cc[js]**2).sum(-1)[:,None]-2*cc[js]@X.T)
  D2=np.maximum(0,(Z**2).sum(-1)[None,:]+(dd[js]**2).sum(-1)[:,None]-2*dd[js]@Z.T)
  for jj,i in enumerate(js):
   selI=I[ii];selfw=(selI==i)
   # weight similar descriptors at series and window level; modest own-history bonus
   dists=(D1[jj]*1.25+D2[jj]*.7)**.5
   count=min(1350,ng-1);idx0=np.argpartition(dists,count)[:count]
   idx0=np.union1d(idx0,np.where(selfw)[0]);dist=dists[idx0];ids=ii[idx0];w1=np.exp(-.95*dist);w2=np.exp(-1.45*dist)
   selfi=selfw[idx0]
   # partially pool individual series for behaviors particular to it
   w1[selfi]*=6.;w2[selfi]*=14.
   # guard against all weight going to one series
   w1=w1/(1+.07*np.bincount(I[ids],weights=w1,minlength=n)[I[ids]])
   w2=w2/(1+.06*np.bincount(I[ids],weights=w2,minlength=n)[I[ids]])
   for h in range(hs[i]):
    good=np.isfinite(y[ids,h])
    if not np.any(good):continue
    sel=ids[good];ys=y[sel,h].clip(-22,22);XX=f[sel,h]-ff[i,h];XX=np.clip(XX,-6,6)
    XX=np.column_stack([np.ones(len(sel),np.float32),XX])
    rel=(vs[i]*ys).clip(-2.8,2.8)
    wt=w1[good]*np.exp(-rel)
    w=wt/np.maximum(wt.sum(),1e-12)
    # target-centered (intercept gives query prediction), penalized regression
    coef=np.zeros(XX.shape[1]);lamb=.09 if mi==1 else .055
    ident=np.eye(len(coef))*lamb;ident[0,0]=.0025
    for j in range(iters+1):
     wX=XX.T*w
     coef=np.linalg.solve(wX@XX+ident,wX@ys)
     if j==iters:break
     res=ys-XX@coef
     w=wt/np.sqrt(.28**2+res**2);w=w/np.maximum(w.sum(),1e-12)
    p1=np.clip(coef[0],-9,9)
    # alternative MAPE-weighted median after covariate adjustment
    corr=np.clip(XX[:,1:]@coef[1:],-7,7)
    bw=w2[good]*np.exp(-rel)
    opt=wquant(ys-corr,bw,.5);raw=wquant(ys,bw,.5)
    for k,value in enumerate((p1,opt,raw,(opt+p1)/2)):out[i,h,k]=bb[i,h]+np.clip(value*vs[i],-2.,2.)
 return out
if __name__=='__main__':
 from metafeat import mzdata
 from makeds import data
 from val import ens,witha
 import sys,time
 rs=records()
 for fold in map(int,sys.argv[1:]):
  st=time.time();out=localreg(rs,data(fold,True),data(fold,False),mzdata(fold,True),mzdata(fold,False));p=ens(fold);Y=test_arrays(rs,fold);np.save(f'/tmp/exp/local{fold}.npy',out)
  for k in range(3):score(np.exp(out[:,:,k]),Y,rs,True);score(np.exp(.7*p+.3*out[:,:,k]),Y,rs,True)
  print('time',time.time()-st)
