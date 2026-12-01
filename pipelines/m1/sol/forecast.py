import argparse,json,csv,os
for _thread_var in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS']:
 os.environ[_thread_var]='1'
import numpy as np

def baseline(y,h,m):
 y=np.asarray(y,float);n=len(y)
 if m>1 and n>=2*m:
  means=np.convolve(y,np.ones(m)/m,mode='valid'); center=np.pad(means,(m//2,m-1-m//2),mode='edge')[:n]
  ratios=y/np.maximum(center,1e-8)
  season=np.array([np.mean(ratios[np.arange(n)%m==j][-4:]) for j in range(m)]);season/=season.mean()
  z=y/season[np.arange(n)%m]
 else:season=np.ones(m);z=y
 k=min(len(z),max(8,2*m));t=np.arange(k);b=np.polyfit(t,z[-k:],1)[0]
 level=.6*z[-1]+.4*np.mean(z[-min(3,n):]);b=np.clip(b,-abs(level)*.1,abs(level)*.1)
 hs=np.arange(1,h+1);p=(level+.5*b*np.cumsum(.94**hs))*season[(n+np.arange(h))%m]
 return np.maximum(p,np.mean(y)*.01)

def calibration_factor(y,m,coef):
 z=np.log(np.maximum(np.asarray(y,float),1e-9));d=z[m:]-z[:-m] if len(z)>m else np.diff(z)
 longvar=min(float(np.var(d[-(3*m+6):])),3.0);shortvar=min(float(np.var(d[-6:])),3.0)
 noise=min(longvar,max(.02,3*shortvar))
 return float(np.exp(coef[0]+coef[1]*noise))

def _stats_worker(r):
 from stats_models import stat_preds
 return stat_preds(r['y'],r['horizon'],r['season_length'])

def main():
 import concurrent.futures
 from stats_models import stat_preds,NAMES
 from tabular import features
 import lightgbm as lgb
 ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 root=os.path.dirname(os.path.abspath(__file__));task=json.load(open(os.path.join(a.input,'task.json')))
 rows=[json.loads(s) for s in open(os.path.join(a.input,'train.jsonl'))]
 config=json.load(open(os.path.join(root,'ensemble.json')));names=config['names']
 with concurrent.futures.ProcessPoolExecutor(max_workers=min(5,max(1,len(rows)))) as ex:
  ps=list(ex.map(_stats_worker,rows,chunksize=4))
 P=np.concatenate(ps); xx=[];ss=[];bb=[]
 for r in rows:
  x,scale,b=features(r['y'],r['horizon'],r['season_length'],r['category']);xx.append(x);ss.extend([scale]*len(x));bb.extend(b)
 xx=np.concatenate(xx);ss=np.array(ss);bb=np.array(bb)
 mx=None;mb=None
 if any(n.startswith('meta_') for n in names):
  from meta_features import feats
  mxs=[];mbs=[]
  for r,sp in zip(rows,ps):
   x,scale,b=feats(r['y'],r['horizon'],r['season_length'],r['category'],sp=sp);mxs.append(x);mbs.extend(b)
  mx=np.concatenate(mxs);mb=np.array(mbs)
 for name in names[len(NAMES):]:
  if name.startswith('loc_'):
   from local_models import CONFIGS,local_preds
   cfg=CONFIGS[int(name.split('_')[1])];p=np.concatenate([local_preds(r['y'],r['horizon'],r['season_length'],[cfg])[:,0] for r in rows])
  elif name.startswith('meta_'):
   model=lgb.Booster(model_file=os.path.join(root,name+'.txt'));z=model.predict(mx,num_threads=2)
   if name=='meta_log':p=np.exp(np.clip(z,-10,10))*mb*ss
   elif name in ['meta_ratio','meta_small','meta_big']:p=np.maximum(z,0)*mb*ss
   else:p=np.maximum(z+mb,0)*ss
  elif not name.startswith('net'):
   model=lgb.Booster(model_file=os.path.join(root,name+'.txt'));z=model.predict(xx,num_threads=2)
   if name=='ratio':p=z*bb*ss
   elif name=='logratio':p=np.exp(np.clip(z,-10,10))*bb*ss
   else:p=(z+(bb if name in ['resid','l2','l2long','l1long'] else 0))*ss
  else:
   import torch
   from neural import sample,Net
   torch.set_num_threads(1);device='cuda' if torch.cuda.is_available() else 'cpu';data=torch.load(os.path.join(root,name+'.pt'),map_location=device,weights_only=True);net=Net(data['kind']).to(device);net.load_state_dict(data['state_dict']);net.eval();xs=[];bs=[];sc=[]
   for r in rows:
    x,b,scale=sample(r['y'],r['horizon'],r['season_length'],r['category']);xs.append(x);bs.append(b);sc.append(scale)
   with torch.no_grad():pred=net(torch.tensor(np.array(xs),device=device),torch.tensor(np.array(bs),device=device)).cpu().numpy()
   p=np.concatenate([pred[i,:r['horizon']]*sc[i] for i,r in enumerate(rows)])
  if name in config.get('refit_blend',{}):
   p=np.maximum(p,0)
   model=lgb.Booster(model_file=os.path.join(root,name+'_refit.txt'))
   z=model.predict(mx if name.startswith('meta_') else xx,num_threads=2)
   if name=='meta_log':pr=np.exp(np.clip(z,-10,10))*mb*ss
   elif name.startswith('meta_'):pr=np.maximum(z,0)*mb*ss
   elif name=='l2':pr=(z+bb)*ss
   else:pr=z*ss
   alpha=config['refit_blend'][name];p=(1-alpha)*p+alpha*pr
  P=np.column_stack([P,np.maximum(p,0)])
 with open(a.output,'w') as f:
  w=csv.writer(f);w.writerow(['origin_id','series_id','step','prediction']);start=0
  for r in rows:
   weights=np.array(config['weights'][r['frequency']]);h=r['horizon'];p=np.maximum(P[start:start+h]@weights,0);start+=h
   if 'calibration' in config:p*=calibration_factor(r['y'],r['season_length'],config['calibration'])
   p=np.nan_to_num(p,nan=float(r['y'][-1]),posinf=float(r['y'][-1]),neginf=float(r['y'][-1]))
   for i,x in enumerate(p):w.writerow([task['origin_id'],r['series_id'],i+1,float(x)])
if __name__=='__main__':main()
