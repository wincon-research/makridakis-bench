import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pickle,json
from scipy.ndimage import uniform_filter1d
from scipy.optimize import linprog
from statlib import predict,regression

def wmed(v,w=None):
 v=np.array(v);w=np.ones(len(v)) if w is None else np.array(w);order=np.argsort(v);return v[order[np.searchsorted(np.cumsum(w[order]),w.sum()/2)]]
def extra(y,h,m,s):
 y=np.array(y,float);n=len(y);kind=s[0]
 if kind=='wm':
  v=y[-min(n,max(2,int(s[1]*m))):];return np.full(h,wmed(v,1/np.maximum(v,1e-8)))
 if kind=='lad':
  _,window,log,damp,pen=s;w=min(n,int(window*m)) if window else n;scale=np.mean(y[-m:]);v=y[-w:]/scale;z=np.log(v) if log else v
  ix=np.arange(n-w,n);X=np.column_stack([np.ones(w),(ix-n+1)/m,np.eye(m)[ix%m]]);p=X.shape[1]
  wt=np.ones(w) if log else 1/np.maximum(v,.01)
  # seasonal shrink penalty via pseudo-observations
  P=np.zeros((m,p));P[:,2:]=np.eye(m);X=np.r_[X,P];z=np.r_[z,np.zeros(m)];wt=np.r_[wt,np.ones(m)*pen*w/m];w=len(z)
  obj=np.r_[np.zeros(p),wt];A=np.r_[np.c_[X,-np.eye(w)],np.c_[-X,-np.eye(w)]];b=np.r_[z,-z]
  opt=linprog(obj,A_ub=A,b_ub=b,bounds=[(None,None)]*p+[(0,None)]*w,method='highs');coef=opt.x[:p]
  f=coef[0]+coef[1]*np.cumsum(damp**np.arange(1,h+1))/m+coef[2:][np.arange(n,n+h)%m]
  return np.exp(np.clip(f,-20,20))*scale if log else np.maximum(f,.01)*scale
 if kind=='smed':
  _,window,levelwin,trend,shrink=s
  sf0=regression(y,m,m,window,0,1,True,.2,True);sf0/=np.exp(np.mean(np.log(sf0)))
  sf=np.roll(sf0,n%m)**shrink # regression future starts phase n%m; roll into phase-zero
  ds=y/sf[np.arange(n)%m];w=min(n,int(levelwin*m));level=wmed(ds[-w:],1/ds[-w:])
  slope=0
  if n>=2*m:slope=np.log(wmed(ds[-m:],1/ds[-m:])/wmed(ds[-2*m:-m],1/ds[-2*m:-m]))/m
  level*=np.exp(slope*(w-1)/2*trend)
  return level*np.exp(slope*trend*np.cumsum(.95**np.arange(1,h+1)))*sf[np.arange(n,n+h)%m]
 if kind=='bias':
  base,fac=s[1:];return predict(y,h,m,base)*fac
 raise ValueError(s)

def specs():
 s=[]
 for w in [.25,.5,1,2,3]:s.append(('wm',w))
 for win in [2,3,4,0]:
  for log in [False,True]:
   for damp in [.9,1]:s.append(('lad',win,log,damp,.25))
 for win in [3,5]:
  for lw in [.5,1,2]:
   for tr in [0,.5]:
    for sh in [.5,1]:s.append(('smed',win,lw,tr,sh))
 for base in [('sf','dot',0,True),('sf','ZZZ_N',0,False),('sf','arima',0,False),('sf','ANN_N',0,True)]:
  for fac in [.8,.9,.95]:s.append(('bias',base,fac))
 return s

def run(i):
 r=R[i];cuts,_=D['results'][i];y=np.array(r['y']);h=r['horizon'];m=r['season_length'];ps=[]
 for t in cuts:
  pp=[]
  for spec in S:
   try:p=extra(y[:t],h,m,spec)
   except:p=np.full(h,np.median(y[:t][-m:]))
   pp.append(p)
  ps.append(pp)
 return i,(cuts,np.array(ps))
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor,as_completed
 D=pickle.load(open('/work/stats_results.pkl','rb'));R=D['records'];S=specs();out={}
 with ProcessPoolExecutor(max_workers=3) as ex:
  for f in as_completed([ex.submit(run,i) for i in range(len(R))]):
   i,p=f.result();out[i]=p;print(i,flush=True)
 pickle.dump({'records':R,'specs':S,'results':out},open('/work/extra_results.pkl','wb'))
