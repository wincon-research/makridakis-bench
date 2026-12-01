import numpy as np,os,warnings
from concurrent.futures import ProcessPoolExecutor
def block(args):
    name,h,s,arr=args
    warnings.filterwarnings('ignore')
    from statsforecast.models import DynamicOptimizedTheta,AutoETS,AutoCES
    cls={'dot':DynamicOptimizedTheta,'ets':AutoETS,'ces':AutoCES}[name]
    model=cls(s)
    p=[]
    for y in arr:
        try:
            f=model.forecast(y,h)['mean']
            if not np.isfinite(f).all():raise ValueError()
            f=np.clip(f,min(y.min()*.25,y[-1]),max(y.max()*2.,y[-1])) # guard numerical failures
        except Exception:f=np.repeat(y[-1],h)
        p.append(f)
    return np.stack(p)
def prediction(d,name,off=0,workers=4):
    n=d['lens'];h=d['h'];s=d['s'];st=n.cumsum()-n;arr=[d['y'][k:k+l-off].astype('float64') for k,l in zip(st,n)]
    count=min(200,max(1,len(arr)//100));step=(len(arr)+count-1)//count
    tasks=[(name,h,s,arr[i:i+step]) for i in range(0,len(arr),step)]
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers) as ex:res=list(ex.map(block,tasks))
    else:res=[block(t) for t in tasks]
    return np.concatenate(res)
if __name__=='__main__':
 from data import cached
 from evalmodels import evaluate,get
 import sys,time
 for name in ['dot','ces','ets']:
    for g in (['YEARLY','QUARTERLY','MONTHLY'] if name=='dot' else (['YEARLY','QUARTERLY'] if name=='ces' else ['YEARLY'])):
        d=cached(g);t=time.time();p=prediction(d,name,d['h'],int(os.getenv('NWORK','4')));np.save('/tmp/research/'+g+'_classic_'+name+'.npy',p)
        print(g,name,evaluate(get(g)[0],p,get(g)[1]),round(time.time()-t,1),flush=True)
