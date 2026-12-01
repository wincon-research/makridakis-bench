import numpy as np
from numba import njit
from features import slope,wquant
@njit(cache=True)
def seasonal(x,m):
 n=len(x);p=np.zeros(m); pnew=p.copy()
 if m<2 or n<m:return p,pnew
 idx=np.arange(n)%m
 # robust location in moving cycle remove seasonal effects iteratively
 z=x.copy()
 for rep in range(2):
  v=np.zeros(n)
  for i in range(n):
   k=min(m+1,n);a=max(0,min(i-k//2,n-k));win=z[a:a+k]
   tt=i-a-(k-1)/2;sl=slope(win)
   if rep==0 and k>m:
    v[i]=np.mean((win[:-1]+win[1:])*.5)+tt*sl*.55
   else:
    v[i]=np.median(win-sl*(np.arange(k)-(k-1)/2))+tt*sl
  d=x-v
  var=0.
  for j in range(m):
   xx=d[j::m]
   if len(xx)>0:
    ww=.82**(np.arange(len(xx))[::-1])
    p[j]=np.median(xx)*.52+.48*np.mean(xx);pnew[j]=np.sum(ww*xx)/np.sum(ww)
   else:p[j]=0.;pnew[j]=0.
  p-=np.mean(p);pnew-=np.mean(pnew)
  v1=np.mean(p**2);v2=np.mean((d-p[idx])**2)
  sh=max(0.,1-1.1*v2/((v1+1e-15)*max(.5,n/m-1)))
  p*=sh;pnew*=.7+.3*sh
  z=x-p[idx]
 return p,pnew
@njit(cache=True)
def tolog(v,mode,scale,ll,hh):
 if mode==0:return min(hh,max(ll,v+np.log(scale)))
 else:return min(hh,max(ll,np.log(max(np.exp(ll),v*scale))))
@njit(cache=True)
def localpred(y,m,h):
 n=len(y);scale=max(1e-9,np.median(y[-min(n,2*m+5):]))
 med=np.log(scale);ll=max(np.log(max(np.min(y),1e-12)) - 1.6,med-4);hh=min(np.log(np.max(y))+1.3,med+3)
 yh=np.log(np.maximum(y,1e-12))
 M=48
 P=np.zeros((h,M));steps=np.arange(1,h+1)
 for mode in range(2):
  x=yh-np.log(scale) if mode==0 else y/scale
  s,snew=seasonal(x,m);z=x-s[np.arange(n)%m];eps=1e-7
  bglob=slope(z)
  # penalized local linear regression
  trends=np.zeros(4);levels=np.zeros(4)
  for k in range(4):
   base=(2.3,5.0,12.0,32.0)[k]*(.8 if m==1 else 1.)
   t=np.arange(n)-(n-1);w=np.exp(t/base);w/=sum(w)
   mt=sum(w*t);mv=sum(w*z)
   b=sum(w*(t-mt)*(z-mv))/(sum(w*(t-mt)**2)+eps)
   # robust single reweighting
   res=z-(mv+b*(t-mt))
   ww=w/(1+np.abs(res)/(sum(w*np.abs(res))*2.8+eps));ww/=sum(ww)
   mt=sum(ww*t);mv=sum(ww*z);b=sum(ww*(t-mt)*(z-mv))/(sum(ww*(t-mt)**2)+eps)
   levels[k]=mv-b*mt;trends[k]=b
  dz=np.diff(z)
  dev=np.mean(np.abs(dz))+eps if n>1 else eps
  if n>2: dev=.55*dev+.45*np.median(np.abs(dz))
  # ensemble ES parameter posterior, 1-step robust innovations
  stat=np.zeros((18,4));cnt=0
  for alpha in (.12,.35,.65,.94):
   for bt in (0.,.075,.22):
    b0=.65*trends[2]+.35*bglob
    b=b0;l=z[0];err=0.;wgt=0.
    for j in range(1,n):
     e=z[j]-(l+b);damp=.95
     err+=(abs(e)+.15*min(3*dev,abs(e))**2/(dev+eps))*(.985**(n-1-j));wgt+=.985**(n-1-j)
     ec=np.sign(e)*min(abs(e),4.5*dev+eps)
     l=l+b+alpha*ec;b=b*damp+(1-damp)*b0+bt*alpha*ec
    stat[cnt,0]=l;stat[cnt,1]=b;stat[cnt,2]=err/(wgt+eps)+.012*dev;stat[cnt,3]=alpha;cnt+=1
  w=(np.min(stat[:cnt,2])/stat[:cnt,2])**min(20.,max(4.,np.sqrt(n)*1.6))
  w=w/np.sum(w)
  ls=sum(stat[:cnt,0]*w);be=sum(stat[:cnt,1]*w);alpha=sum(stat[:cnt,3]*w)
  # correction for extreme and very rapid trends at ends
  bmax=max(dev*1.3,abs(trends[1]),eps)
  be=min(bmax,max(-bmax,be))
  # level, step-difference AR
  u=z[:-1];v=z[1:]
  if n>3:
   phi=min(.985,max(-.7,np.sum((u-u.mean())*(v-v.mean()))/(np.sum((u-u.mean())**2)+eps)))
   a0=v.mean()-phi*u.mean()
   phid=min(.8,max(-.75,np.sum((dz[1:]-dz.mean())*(dz[:-1]-dz.mean()))/(np.sum((dz[:-1]-dz.mean())**2)+eps)))
  else:phi=.6;a0=z.mean()*.4;phid=0.
  # heteroscedastic expected MAPE estimators; local weighted median, linear detrend
  t=np.arange(n)-(n-1);ww=np.exp(t/(8. if m<12 else 16.))
  response=np.maximum(y,scale*.005) if mode==1 else np.exp(yh)
  wc=ww*np.exp(np.clip(-(yh-med),-3,3))
  bww=.4*trends[1]+.4*trends[2]+.2*trends[3]
  wm=wquant(z,wc,.5);qline=wquant(z-bww*t,wc,.5)
  # estimated current quantile shift from variation e.g. log-Normal MAPE
  err=z[1:]-z[:-1] if n>1 else np.zeros(1)
  scl=dev if mode==0 else dev/max(.01,abs(ls))
  adj=min(.9,max(0.,scl**2)*.70)
  # last two cycles of growth instead of long trend
  j0=max(1,min(n//2,m))
  by=(np.mean(z[-j0:])-np.mean(z[-2*j0:-j0]))/j0 if n>=2*j0 else be
  lp=z[-1];ar=z[-1];ard=z[-1];delta=dz[-1] if n>1 else 0.
  for j in range(h):
   d=j+1;idx=(n+j)%m;ss=s[idx]
   ar=ar*phi+a0;delta=phid*delta+(1-phid)*be*.45;ard+=delta
   vals=np.array((lp,ls,ls+be*(1-.94**d)/.06,ls+be*d,ls+.5*bglob*d,ls+bww*(1-.96**d)/.04,
                  levels[0]+trends[0]*(1-.80**d)/.20,levels[1]+trends[1]*(1-.93**d)/.07,levels[2]+trends[2]*(1-.98**d)/.02,
                  levels[3]+trends[3]*d,z.mean()+bglob*((n-1)/2+d),ar,ard,wm,qline+bww*(1-.94**d)/.06,
                  ls,ls+be*(1-.94**d)/.06,ls+be*(1-.94**d)/.06,ls+.5*by*(1-.96**d)/.04,
                  np.mean(z[-min(6,n):]),np.mean(z),wquant(z,wc,.25),z[max(0,n-1)],qline))
   for k in range(24):
    season=ss
    if k==15:season=0.
    if k==16:season=snew[idx]
    if k==17:season=0.5*(ss+snew[idx])
    if k==22:
     season=0.
     vals[k]=x[max(0,n+j-(j//m+1)*m)]
    p=tolog(vals[k]+season,mode,scale,ll,hh)
    if k==17:p-=adj
    P[j,k+24*mode]=p
 return P
