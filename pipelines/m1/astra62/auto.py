import numpy as np
from numba import njit
from experts import seasonal
from features import slope
from common import *
@njit(cache=True)
def armix(y,m,h,mode):
 n=len(y);scale=max(1e-9,np.median(y[-min(n,max(4,m)):]))
 x=np.log(np.maximum(y/scale,1.e-10)) if mode==0 else y/scale-1
 seas,s2=seasonal(x,m);z=x-seas[np.arange(n)%m];diff=np.diff(z)
 sd=(np.mean(np.abs(diff))+.003) if n>1 else .03
 noise=min(sd,np.std(z)+.001)
 p=np.zeros((h,4));cnt=0
 # fit several difference orders and softly average autoregressive lag orders via penalized likelihood
 for diffmode in range(3):
  ar=z.copy();dr=0.
  if diffmode==1:
   ar=np.diff(z);dr=(np.median(ar)*.3+np.mean(ar)*.7) if len(ar) else 0.
  if diffmode==2:
   dr=.7*slope(z);ar=z-dr*np.arange(n)
  if len(ar)<2:continue
  ar_mu=dr*.7 if diffmode==1 else np.mean(ar)
  ar=(ar-ar_mu)/sd;nz=len(ar)
  pf=np.zeros((10,h));obj=np.zeros(10);rc=0
  for order in (1,2,4,7,12):
   if nz<order*2+3:continue
   for prior in (.8,4.):
    R=np.zeros((nz-order,order+1))
    for i in range(nz-order):
     R[i,0]=1.;R[i,1:]=ar[i:i+order][::-1]
    yt=ar[order:];pp=np.zeros(order+1)
    if diffmode!=1:pp[1]=.71
    lam=prior*(1+np.arange(order+1)*.23)**2
    lam[0]=prior*.5 if diffmode!=1 else prior*1.5
    w=np.ones(len(yt))
    for it in range(3):
     xx=R.T*w
     coef=np.linalg.solve(xx@R+np.diag(lam),xx@yt+lam*pp)
     resid=yt-R@coef
     if it<2:w=1/np.sqrt(1+(resid/(np.mean(np.abs(resid))*2.7+.1))**2)
    sdev=np.mean(np.abs(resid));squared=np.mean(np.minimum(resid**2,(sdev*4+.1)**2))
    # robust approximate AIC and recency preference
    penalty=.65*(order+.5)/(len(yt)+1)
    obj[rc]=np.log(.07+sdev)+penalty
    arr=np.zeros(nz+h);arr[:nz]=ar;cval=z[-1]
    for j in range(h):
     val=coef[0]+np.dot(arr[nz+j-order:nz+j][::-1],coef[1:]);val=min(max(ar)+2,max(min(ar)-2,val));arr[nz+j]=val
     vv=val*sd+ar_mu
     if diffmode==1:
      cval+=(vv*(.96**(j+1)));vv=cval
     elif diffmode==2:vv+=dr*(n-1+(1-.96**(j+1))/.04)
     vv+=seas[(n+j)%m]
     if mode==1:vv=np.log(min(20.,max(.025,1+vv)))
     adjust=sd**2*squared*min(4.,1+.17*j) if mode==0 else (sd*np.exp(-vv))**2*squared*min(4.,1+.17*j)
     pf[rc,j]=np.log(scale)+min(3.,max(-3.,vv))-.67*min(.95,adjust)
    rc+=1
  if rc:
   w=np.exp(-min(15.,nz*.22)*(obj[:rc]-obj[:rc].min()));w/=w.sum()
   for j in range(h):p[j,diffmode]=np.dot(w,pf[:rc,j])
  else:
   for j in range(h):
    vv=z[-1]+seas[(n+j)%m];p[j,diffmode]=np.log(scale)+(vv if mode==0 else np.log(max(.03,1+vv)))
 p[:,3]=.36*p[:,0]+.45*p[:,1]+.19*p[:,2]
 return p
def arp(rs,fold):
 hmax=max(r['horizon'] for r in rs);p=np.zeros((len(rs),hmax,2,4))
 for i,r in enumerate(rs):
  y=np.array(r['y'][:split(r,fold)],float);h=r['horizon'];m=r['season_length']
  for mode in (0,1):p[i,:h,mode,:]=armix(y,m,h,mode)
 return p
if __name__=='__main__':
 from val import ens
 rs=records()
 for fold in (1,2,3):
  p=arp(rs,fold);np.save(f'/tmp/exp/arp{fold}.npy',p);Y=test_arrays(rs,fold);e=ens(fold)
  for k in (0,1,2,3):
   q=p[:,:,:,k].mean(-1);print('ar',fold,k,end=' ');score(np.exp(q),Y,rs,True);score(np.exp(.75*e+.25*q),Y,rs,True)
