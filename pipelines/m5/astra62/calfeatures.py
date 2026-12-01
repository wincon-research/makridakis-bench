from aggplus import design
from data import *
import scipy.linalg as la
from scipy.ndimage import uniform_filter1d
from copy import copy
def factors(d,o,end):
 g=grouping(d,[3,1]);mat=gmat(g); Y=(mat@d.y[:,:o]).T
 idx=(mat@np.eye(d.snap.shape[0])[d.codes[4]]).argmax(1)
 dt=copy(d);dt.h=end-o;out=np.ones((g.max()+1,end-o),np.float32)
 for sid in np.unique(idx):
  ix=np.flatnonzero(idx==sid);X,pen,tw=design(dt,o,sid,half=700,smooth=150,span=56,eventreg=.26,extra=.7)
  x=X[:o];counts=Y[:,ix];sc=counts[-252:].mean(0).clip(.1)
  z=np.log((counts/sc+.015).clip(.025));w=tw[:o];H=(x.T*w)@x+pen;fac=la.cho_factor(H)
  beta=la.cho_solve(fac,(x.T*w)@z);fit=x@beta;resid=z-fit;sig=np.median(np.abs(resid[-560:]),0).clip(.055)*1.483
  beta=la.cho_solve(fac,(x.T*w)@(fit+resid.clip(-3*sig,3*sig)))
  nk=(o-1+55)//56+1
  # Remove trend/annual level from predicted daily sales, retaining the weekday/SNAP/event profile.
  pat=np.exp((X@beta-X[:,:nk]@beta[:nk]).clip(-5,5))
  trend=uniform_filter1d(pat,size=49,axis=0,mode='reflect')
  # avoid boundary bias within a 7-day cycle
  out[ix]=(pat[o:]/trend[o:]).T.clip(.04,2.7)
 return out
def allfactors(d,end=None):
 T=d.y.shape[1];L=min(len(d.cal),T+d.h)
 G=len(np.unique(grouping(d,[3,1])));C=np.ones((G,L),np.float32)
 # The factor for each block is learned only on dates preceding that block.
 for o in range(280,T,182):
  en=min(o+182,T);C[:,o:en]=factors(d,o,en)
 if L>T:C[:,T:]=factors(d,T,L)
 return C
