import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys,warnings
warnings.filterwarnings('ignore')
from common import *
from statsforecast import models
from concurrent.futures import ProcessPoolExecutor
from scipy.signal import medfilt
ITER=1e-8
NAMES=['base','last','snaive','th','thlog','ets','etslog','etsd','arima','arlog','ces','ceslog','mf','mfma','stlets','dot','dhr','dhrlog','ima','imalog','arfix','arfixlog']
def mod1(name,y,h,m):
 n=len(y)
 if name=='base': return baseline(y,h,m)
 if name=='last': return np.repeat(y[-1],h)
 if name=='snaive': return np.resize(y[-m:],h)
 if n<5 or np.ptp(y)<1e-10: return np.repeat(y[-1],h)
 if n<2*m: m=1
 scl=max(np.median(np.abs(y)),1e-10); y=y/scl
 lg=name.endswith('log') and np.min(y)>0
 if lg: y=np.log(np.maximum(y,1e-8))
 if name=='arlog':name='arima'
 elif name.endswith('log'):name=name[:-3]
 if name=='th': obj=models.AutoTheta(m)
 elif name=='dot': obj=models.DynamicOptimizedTheta(m)
 elif name=='ets': obj=models.AutoETS(m)
 elif name=='etsd': obj=models.AutoETS(m,model='ZAZ',damped=True)
 elif name=='arima': obj=models.AutoARIMA(season_length=m,nmodels=36,max_p=3,max_q=3,max_P=1,max_Q=1,approximation=False)
 elif name=='ces': obj=models.AutoCES(m)
 elif name in ['mf','mfma']:
  obj=models.MFLES(season_length=m if m>1 else None,max_rounds=20,ma=3 if name=='mfma' else None)
 elif name=='stlets':
  obj=models.MSTL(m,trend_forecaster=models.AutoETS(model='ZZN'),stl_kwargs={'robust':True}) if m>1 and n>=3*m else models.AutoETS(m)
 elif name=='ima': obj=models.ARIMA(order=(0,1,1),seasonal_order=(0,1,1) if m>1 else (0,0,0),season_length=m,method='CSS-ML')
 elif name=='arfix':
  obj=models.ARIMA(order=(1,1,0),seasonal_order=(0,1,1) if m>1 else (0,0,0),season_length=m,method='CSS-ML')
 elif name=='dhr':
  t=np.arange(n+h); k=min(m//2,3)
  X=np.column_stack([f(2*np.pi*j*t/m) for j in range(1,k+1) for f in [np.sin,np.cos] if not (2*j==m and f==np.sin)]) if m>1 else None
  obj=models.AutoARIMA(season_length=1,nmodels=24,max_p=2,max_q=2,approximation=False)
 else: raise ValueError(name)
 if name=='dhr' and X is not None: fc=obj.forecast(y=y,h=h,X=X[:n].copy(),X_future=X[n:].copy())['mean']
 else: fc=obj.forecast(y=y,h=h)['mean']
 if lg: fc=np.exp(np.clip(fc,-14,8))
 return fc*scl
def task(ar):
 r,folds,names=ar
 h,m=r['horizon'],r['season_length']
 pp=[]
 for fold in folds:
  y,_=split(r,fold)
  d=np.full((len(names),18),np.nan)
  for j,name in enumerate(names):
   try:
    z=mod1(name,y,h,m)
    if not np.all(np.isfinite(z)): raise ValueError
    z=np.clip(z, .008*np.median(y), max(y)*3) if np.min(y)>0 else z
   except Exception:
    z=baseline(y,h,m)
   d[j,:h]=z
  pp.append(d)
 return pp
def get_stat(rs,folds,names,workers=3):
 args=[(r,folds,names) for r in rs]
 if workers==1: out=[task(arg) for arg in args]
 else:
  with ProcessPoolExecutor(workers) as ex: out=list(ex.map(task,args,chunksize=12))
 return np.asarray(out).transpose(1,2,0,3)
if __name__=='__main__':
 folds=[int(k) for k in sys.argv[1].split(',')]
 nt=int(sys.argv[2]); names=sys.argv[3].split(',') if len(sys.argv)>3 else NAMES
 rs=read(); pp=get_stat(rs,folds,names,nt)
 for f,p in zip(folds,pp):
  for nam,z in zip(names,p):
   np.save(OUT/f'{nam}_{f}.npy',z)
   if f: print(f,nam,report(z,truth(rs,f),rs),flush=True)

def _theta_pair(args):
 r,names=args
 y=np.asarray(r['y'],dtype=float)
 h=int(r['horizon']); m=max(1,int(r['season_length']))
 p=[]
 for name in names:
  try:
   z=mod1(name,y,h,m)
   if not np.all(np.isfinite(z)):raise ValueError('nonfinite model')
   if np.min(y)>0:
    z=np.clip(z,.008*np.median(y),max(y)*3)
  except Exception:
   z=baseline(y,h,m)
  p.append(z)
 if np.min(y)>0:return np.exp(np.log(np.maximum(p,1e-10)).mean(0))
 return np.mean(p,0)

def theta_forecasts(rs,names=('thlog','dot')):
 args=[(r,names) for r in rs]
 if len(rs)<28:
  return [_theta_pair(a) for a in args]
 with ProcessPoolExecutor(min(3,len(rs))) as ex:
  return list(ex.map(_theta_pair,args,chunksize=24))
