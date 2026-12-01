import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[v]='1'
import numpy as np,time,sys
from scipy.optimize import minimize_scalar
from forecast import baseline,seasonal,load
NAMES=['theta50','theta75','theta_local','theta_damp','theta025','theta075','theta_seas','theta_noseas','logtheta75','robust']
def theta(y,h,m,trend=.5,damp=1,force=False):
 z,s=seasonal(y,m)
 if force and m>1 and len(y)>=2*m:
  # robust seasonal ratios from linearly detrended observations
  n=len(y);tr=np.polyval(np.polyfit(np.arange(n),y,1),np.arange(n));rat=y/np.maximum(tr,.01*np.mean(np.abs(y)))
  s=np.array([np.median(rat[np.arange(n)%m==j]) for j in range(m)]);s=np.clip(s/max(np.mean(s),1e-8),.1,10);z=y/s[np.arange(n)%m]
 n=len(z);slope=np.polyfit(np.arange(n),z,1)[0]
 def ses(a,ret=False):
  level=z[0];err=0
  for v in z[1:]:err+=(v-level)**2;level+=a*(v-level)
  return level if ret else err
 a=minimize_scalar(ses,bounds=(.01,.99),method='bounded').x;level=ses(a,True);k=np.cumsum(damp**np.arange(h))
 p=(level+trend*slope*(k-1+(1-(1-a)**n)/a))*s[(n+np.arange(h))%m]
 return np.maximum(p,0) if min(y)>=0 else p

def one(r,fold):
 yy=np.asarray(r['y'],float);h=r['horizon'];m=r['season_length'];cut=len(yy)-fold*h
 if fold>0 and cut<max(8,2*m):return None
 y=yy[:cut];out=[]
 for name in r.get('custom_models',NAMES):
  try:
   if name=='theta50':p=baseline(y[-max(8,2*m,int(len(y)*.5)):],h,m)
   elif name=='theta75':p=baseline(y[-max(8,2*m,int(len(y)*.75)):],h,m)
   elif name=='theta_local':p=baseline(y[-max(8,3*m):],h,m)
   elif name=='theta_damp':p=theta(y,h,m,.5,.9)
   elif name=='theta025':p=theta(y,h,m,.25)
   elif name=='theta075':p=theta(y,h,m,.75)
   elif name=='theta_seas':p=theta(y,h,m,force=True)
   elif name=='theta_noseas':p=theta(y,h,1)
   elif name=='logtheta75':p=np.exp(theta(np.log(np.maximum(y[-max(8,2*m,int(len(y)*.75)):],1e-3)),h,m))
   elif name=='robust':
    z,s=seasonal(y,m);n=min(len(z),max(12,3*m));z=z[-n:];slopes=[(z[j:]-z[:-j])/j for j in range(1,min(n,12))];b=np.median(np.concatenate(slopes));level=np.median(z[-min(n,6):]-b*np.arange(-min(n,6)+1,1));p=(level+b*np.cumsum(.9**np.arange(1,h+1)))*s[(len(y)+np.arange(h))%m]
   if not np.isfinite(p).all():raise ValueError()
   p=np.clip(p,0,max(np.max(y)*10,1)) if min(y)>=0 else p
  except Exception:p=baseline(y,h,m)
  out.append(np.pad(p,(0,18-h),constant_values=np.nan))
 return np.array(out)
def run(fold):
 rows=load('/task');arr=np.full((len(rows),len(NAMES),18),np.nan);t=time.time()
 for i,r in enumerate(rows):
  p=one(r,fold)
  if p is not None:arr[i]=p
  if i%500==0:print(fold,i,round(time.time()-t,1),flush=True)
 np.savez_compressed(f'/work/custom{fold}.npz',pred=arr,names=NAMES)
 if fold:
  from stat_research import report
  report(arr,rows,fold,NAMES)
if __name__=='__main__':run(int(sys.argv[1]))
