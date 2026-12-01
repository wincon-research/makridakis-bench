from occupancy import exposures,forecast_ex
from data import *
import scipy.linalg as la
from threadpoolctl import threadpool_limits
from functools import partial
# group-level log-regression with decomposed local-level trend, weekday/SNAP, holiday and annual effects 
def design(d,o,sid,span=56,smooth=150,yearreg=1.,eventreg=1.,domreg=1.,half=999):
 c=d.cal.iloc[:o+d.h];T=len(c);t=np.arange(T); dow=np.asarray(c.date.dt.dayofweek);dom=c.date.dt.day.values; month=c.month.values
 def cat(v,n=None):
  return np.eye(n or (v.max()+1),dtype=np.float32)[v]
 X=[];P=[]
 def add(x,reg):
  if x.ndim==1:x=x[:,None]
  X.append(x);P.append(np.eye(x.shape[1])*reg if np.isscalar(reg) else reg)
 # linear splines, forecast trend constant after last origin; roughness penalty
 ks=np.r_[np.arange(o-1,-span,-span)[::-1]].astype(float)
 xp=np.abs(np.minimum(t,o-1)[:,None]-ks[None,:])/span;trend=(1-xp).clip(0)
 p=np.eye(len(ks));reg=smooth*np.diff(p,n=2,axis=0).T@np.diff(p,n=2,axis=0)+np.diff(p,axis=0).T@np.diff(p,axis=0)*2+p*.00001
 add(trend,reg)
 wd=cat(dow,7);add(wd,.05)
 snap=d.snap[sid,:T];dmm=cat(dom-1,31)
 add(dmm,4*domreg);add(snap,.1);add(wd*snap[:,None],6);add(cat(np.minimum((dom-1)//5,5),6)[:,None,:].__mul__(wd[:,:,None]).reshape(T,-1),13)
 # short- and long-term weekday/SNAP change
 recent=np.minimum(t-o,0)/365.;recent=np.maximum(recent,-2)
 add(wd*recent[:,None],4);add(snap*recent,2)
 wk=2*np.pi*c.date.dt.dayofyear.values/365.25
 for j in range(1,9):
  sea=np.stack([np.cos(j*wk),np.sin(j*wk)],1);add(sea,yearreg*(1+j*j/2))
  if j<4:add((sea[:,None,:]*wd[:,:,None]).reshape(T,-1),25*j)
 # Sparse event effects with lead/lag for major national holidays.
 major={'Christmas','Thanksgiving','Easter','IndependenceDay','SuperBowl','MemorialDay','LaborDay','NewYear',"Mother's day","Father's day",'Halloween','ValentinesDay'}
 for ev in sorted(set(d.cal.event_name_1.dropna())|set(d.cal.event_name_2.dropna())):
  mask=((c.event_name_1==ev)|(c.event_name_2==ev)).values
  for k in (range(-3,4) if ev in major else [0]):
   v=np.roll(mask,k);rg=(.65 if k==0 else (1.5 if abs(k)==1 else 4.)) if ev in major else 3
   if v[:o].any():add(v,rg*eventreg)
 X=np.ascontiguousarray(np.concatenate(X,1),dtype=np.float64);pen=la.block_diag(*P);w=np.exp2(np.minimum(t-o,0)/half)
 return X,pen,w
def fitagg(d,o,cols=[3,1],opts=None,ex=None,exfut=None):
 cfg=dict(span=56,smooth=150,yearreg=1.,eventreg=1.,domreg=1.,half=800,lastfix=.5,decay=28)
 if opts:cfg.update(opts)
 cfg=cfg.copy();extrap=cfg.pop('extrap',0);lastfix=cfg.pop('lastfix');decay=cfg.pop('decay')
 g=grouping(d,cols);mat=gmat(g)
 Y=(mat@d.y[:,:o]).T
 if ex is not None and isinstance(ex,dict):
  sp,fut=ex['scale'],ex['future'];power=1.;Y=Y/sp.T
 elif ex is not None:
  w,kind,power,tr,season=ex
  scale,cnt,r,w,gx,weight=exposures(d,o,w,kind)
  assert np.array_equal(g,gx)
  sp=np.repeat(scale,w,axis=1);sp=np.concatenate([sp[:,:1].repeat(r,axis=1),sp],axis=1)
  fut=np.repeat(forecast_ex(scale,w,tr,season,d.h),w,axis=1) if exfut is None else exfut
  Y=Y/sp.T**power
 # use weighted SNAP for groups that span states? infer dominant state alias when using multi-state group
 state=mat@np.eye(d.snap.shape[0])[d.codes[4]];idx=state.argmax(1)
 P=np.zeros((len(g) if False else Y.shape[1],d.h),np.float32)
 Xall={}
 for sid in np.unique(idx):
  ix=np.flatnonzero(idx==sid);X,pen,tw=design(d,o,sid,**cfg)
  # excluding low-reliability early periods globally. Handle Christmas shutdowns in log1p via clipping.
  counts=Y[:,ix];sc=counts[-364:].mean(0).clip(.1)
  logy=np.log((counts/sc+.015).clip(.035))
  w=tw[:o];x=X[:o];z=logy
  pre=la.solve((x.T*w)@x+pen,(x.T*w)@z,assume_a='pos')
  fit=x@pre;resid=z-fit
  # replace extremely atypical observations on re-fit; annual Christmas effects need correct for exceptional zeroes separately
  sig=np.median(np.abs(resid[-730:]),axis=0).clip(.035)*1.483
  z=fit+np.clip(resid,-3*sig,3*sig)
  coef=la.solve((x.T*w)@x+pen,(x.T*w)@z,assume_a='pos')
  f=x@coef;res=logy-f
  # smooth endpoint residual, variance correction for mean on level scale
  rw=2**((np.arange(o)-o)/decay);bs=np.average(res.clip(-2.5*sig,2.5*sig),weights=rw,axis=0)*lastfix
  pred=(np.exp(X[o:]@coef+bs+.5*sig**2)-.015)*sc
  if extrap:
   # the trend spline's last segment slope, damped against excessive continuation of local shocks.
   nk=(o-1+cfg['span']-1)//cfg['span']+1
   coeftrend=(coef[nk-1]-coef[nk-2])/cfg['span']
   pred=pred*np.exp(np.arange(1,d.h+1)[:,None]*coeftrend.clip(-.004,.004)*extrap)
  P[ix]=pred.T
 if ex is not None:P*=fut**power
 return P.clip(.001),g
def adjust(p,P,g,weight=1):
 ratio=(P/(gmat(g)@p).clip(.001)).clip(.5,2.)
 return p*(ratio[g]**weight)
