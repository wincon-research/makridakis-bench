import numpy as np
from numba import njit
from experts import seasonal
from features import slope,wquant
from common import *
@njit(cache=True)
def segfit(y,m,h,mode,pen):
 n=len(y);scale=np.median(y[-min(n,12):]);x=np.log(np.maximum(y,1e-12)/scale) if mode==0 else y/scale-1
 t=np.arange(n);s,s2=seasonal(x,m);z=x-s[t%m];dx=np.diff(z);dx=dx if len(dx) else np.zeros(1)
 noise=max(.0005,.22*np.mean(np.abs(dx-np.median(dx)))+.68*np.median(np.abs(dx-np.median(dx)))+np.median(np.abs(dx))*.06)
 var=noise**2
 # Probabilistic segmentation via weighted marginal likelihood of constant and local trend regimes.
 # unknown segment residual variance; shrink toward robust global estimate with a few degrees of freedom.
 lik=np.zeros((n,n));slopes=np.zeros_like(lik);levs=slopes.copy();var2=slopes.copy()
 for a in range(n):
  sm=0.;ss=0.;sxt=0.
  for b in range(a,n):
   l=b-a+1;v=z[b]-z[a];sm+=v;ss+=v*v;sxt+=v*(l-1);mu=sm/l;st=(l-1)/2;vt=l*(l*l-1)/12.
   xy=sxt-st*sm;r0=max(1.e-12,ss-sm*mu);scaleB=.65 if m==1 else .3
   slope1=xy/(vt+1/scaleB**2);r1=max(1e-12,r0-slope1*xy);s0=var*3.5
   # integrated Student-t evidence, mixture with flat segment. additional penalty for short segments
   ll0=-.5*(l+3.5)*np.log((s0+r0)/(var*(l+3.5))) - .5*np.log(l+1)
   ll1=-.5*(l+3.5)*np.log((s0+r1)/(var*(l+3.5))) - .5*np.log((l+1)*(1+vt*scaleB**2))
   mix=1/(1+np.exp(min(40.,max(-40.,ll0-ll1))))
   lik[a,b]=max(ll0,ll1)+np.log1p(np.exp(-abs(ll0-ll1))) - .693
   slopes[a,b]=slope1*mix;levs[a,b]=mu+z[a]+slope1*mix*st;var2[a,b]=(s0+r0*(1-mix)+r1*mix)/(l+3.5)
 # prequential soft aggregation over possible most recent regimes
 dp=np.zeros(n+1)
 for b in range(n):
  a=np.arange(b+1);ll=dp[:b+1]+lik[:b+1,b]-(a>0)*(pen+.60*np.log(n))
  best=max(ll);dp[b+1]=best+np.log(np.exp(ll-best).sum())
 p=dp[:n]+lik[:,n-1]-(np.arange(n)>0)*(pen+.60*np.log(n))
 w=np.exp(p-max(p));w/=np.sum(w);out=np.zeros((h,4));probs=np.zeros(n);fc=np.zeros(n)
 for j in range(h):
  d=j+1;ph=(n+j)%m
  for a in range(n):
   b=slopes[a,n-1];lv=levs[a,n-1];l=n-a
   # allow continuous drift into near future, then increasing chances of a break.
   # anchoring recent level for autoregressive residuals
   res=z[a:]-(lv+(np.arange(l)-(l-1))*b);D=res[:-1];E=res[1:]
   phi=min(.94,max(-.45,(np.sum(D*E))/(np.sum(D*D)+var*4))) if l>1 else 0.
   damp=.94 if m==1 else .956
   mu=lv+(.92*b)*(1-damp**d)/(1-damp)+res[-1]*phi**d+s[ph]
   sig2=var2[a,-1]*(1+phi**2+1.5/min(l,20)) # observation/level uncertainty and some slope uncertainty
   # raw-scale GP-like variance-to-mape correction
   if mode==0:
    fc[a]=np.log(scale)+mu;vv=min(1.8,sig2)
   else:
    fc[a]=np.log(scale*max(.025,1+mu));vv=min(1.8,sig2/max(.025,1+mu)**2)
   fc[a]=min(np.log(scale)+3,max(np.log(scale)-3,fc[a]));probs[a]=vv
  out[j,0]=np.sum(w*fc);out[j,1]=np.sum(w*(fc-.72*probs));out[j,2]=wquant(fc-.7*probs,w,.5);out[j,3]=np.sum(w*(fc-np.sum(w*fc))**2)
 return out
def predreg(rs,fold=0):
 H=max(r['horizon'] for r in rs);v=np.zeros((len(rs),H,2,4))
 for i,r in enumerate(rs):
  y=np.array(r['y'][:split(r,fold)],float);m=r['season_length'];h=r['horizon']
  for mode in (0,1):
   v[i,:h,mode]=(segfit(y,m,h,mode,3.2)+segfit(y,m,h,mode,6.5))*.5
 return v
if __name__=='__main__':
 from val import ens
 rs=records()
 for fold in (1,2,3):
  v=predreg(rs,fold);np.save(f'/tmp/exp/reg{fold}.npy',v);Y=test_arrays(rs,fold);p=ens(fold)
  for mode in (0,1):
   for k in (0,1):
    q=v[:,:,mode,k];score(np.exp(q),Y,rs,True);score(np.exp(.73*p+.27*q),Y,rs,True)
