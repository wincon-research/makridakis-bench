from data import *
import numba as nb
@nb.njit(cache=True,parallel=True)
def filtering(y,release,a,b,lifetime):
 n,T=y.shape
 af=np.empty((n,T),np.float32);mu=np.empty((n,T),np.float32)
 for s in nb.prange(n):
  on=.15;pos=1.8;expo=4.;units=3.2;forget=1-1/lifetime
  for t in range(T):
   if t<release[s]:
    af[s,t]=0.;mu[s,t]=.8;continue
   p=min(.985,max(.035,pos/expo));prior=(1-a)*on+b*(1-on)
   if y[s,t]>0:on=1.
   else:on=prior*(1-p)/(1-prior*p)
   # protect latent estimates from drifting downward through extremely long dormant intervals
   rate=forget**on
   expo=rate*expo+on;pos=rate*pos+(y[s,t]>0);units=rate*units+y[s,t]
   af[s,t]=on;mu[s,t]=units/max(expo,.01)
 return af,mu
@nb.njit(cache=True,parallel=True)
def smooth(af,a,b):
 n,T=af.shape;out=np.empty((n,T),np.float32)
 for s in nb.prange(n):
  sm=af[s,T-1];out[s,T-1]=sm
  for i in range(T-2,-1,-1):
   p=af[s,i];prior=p*(1-a)+(1-p)*b
   sm=min(1.,max(0.,p*((1-a)*sm/max(1e-7,prior)+a*(1-sm)/max(1e-7,1-prior))))
   out[s,i]=sm
 return out
def filt(d,a=1/125,b=1/40,lifetime=120):
 week0=np.argmax(d.price>0,axis=1);release=np.searchsorted(d.k,week0)
 return filtering(d.y,release,a,b,lifetime)
def exposure_hmm(d,o,af,mu,kind=.7,a=1/125,b=1/40,tr=.85,season=.35,hsize=7,pow=1.):
 from occupancy import forecast_ex
 g=grouping(d,[3,1]);mat=gmat(g)
 sm=smooth(np.ascontiguousarray(af[:,:o]),a,b)
 # current weights reflect potential demand when actively supplied. Historically conditional ratio fitted on same weights.
 rate=(mu[:,o-1]+.06)**kind;cnt=mat@rate
 exp=((mat@(sm*rate[:,None]))/cnt[:,None]).clip(.025,.9995)
 k=o//hsize;s=exp[:,o-k*hsize:].reshape(len(exp),k,hsize).mean(2);fut=np.repeat(forecast_ex(s,hsize,tr,season,d.h),hsize,axis=1)
 return exp**pow,fut**pow
if __name__=='__main__':
 d=read('/task',True);af,mu=filt(d)
 for j in [13,6,5,4,3,2,1,0]:
  o=d.y.shape[1]-j*28;print(o,'filtered on',np.mean(af[:,o-28:o]),'mean rate',np.mean(mu[:,o-1]),flush=True)
