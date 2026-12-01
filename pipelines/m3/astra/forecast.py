import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['NUMEXPR_NUM_THREADS']='1'
import argparse,json,csv,pickle,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def key(r):return hashlib.sha256(np.asarray(r['y'],np.float64).tobytes()+str((r['horizon'],r['season_length'])).encode()).hexdigest()
def fit_stat_record(job):
 r,use_more=job
 from stat_models import predict
 p=predict(r['y'],r['horizon'],r['season_length'])
 if use_more:
  from stat_more import predict as more
  p=np.concatenate([p,more(r['y'],r['horizon'],r['season_length'])])
 return key(r),p

def fit_local_record(r):
 from local_features import local_feature
 return key(r),local_feature(r)

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);a=p.parse_args();inp=Path(a.input)
 task=json.load(open(inp/'task.json'));records=[json.loads(l) for l in open(inp/'train.jsonl')];config=json.load(open(ROOT/'ensemble.json'));names=config['names']
 cache=pickle.load(open(ROOT/'stat_cache.pkl','rb'));extras={}
 missing=[r for r in records if key(r) not in cache['pred']]
 if missing:
  from concurrent.futures import ProcessPoolExecutor
  with ProcessPoolExecutor(max_workers=min(6,os.cpu_count() or 1)) as ex:
   cache['pred'].update(ex.map(fit_stat_record,[(r,'arima' in names) for r in missing],chunksize=5))
 gates=[]
 if config.get('gates'):
  import torch
  from gating import Gate,HorizonGate,CalGate,gate_features
  torch.set_num_threads(1)
  for path in config['gates']:
   info=torch.load(ROOT/path,map_location='cpu',weights_only=False);model=(CalGate if info.get('calibration',False) else HorizonGate if info.get('horizon',False) else Gate)(len(info['mu']),len(info['names']),info['width']);model.load_state_dict(info['state']);model.eval();gates.append((info,model))
 local_cache={}
 if any(info.get('local',False) for info,model in gates):
  local_cache=pickle.load(open(ROOT/config['local_cache'],'rb'))
  missing=[r for r in records if key(r) not in local_cache]
  if missing:
   from concurrent.futures import ProcessPoolExecutor
   with ProcessPoolExecutor(max_workers=min(6,os.cpu_count() or 1)) as ex:local_cache.update(ex.map(fit_local_record,missing,chunksize=5))
 for name in names:
  if name.startswith(('neural_','basis_')):
   import torch
   torch.set_num_threads(1);kind,tag=name.split('_');models=torch.load(ROOT/f'{kind}_full_{tag}.pt',map_location='cpu',weights_only=False)
   if kind=='neural':
    from neural_models import neural_predict
    extras[name]=neural_predict(records,models)
   else:
    from neural_basis import basis_predict
    extras[name]=basis_predict(records,models)
  elif name.startswith('tab_'):
   import torch
   from tabular_nn import tab_predict
   torch.set_num_threads(1);info=torch.load(ROOT/('tab_full_'+name[4:]+'.pt'),map_location='cpu',weights_only=False);extras[name]=tab_predict(records,info)
  elif name.startswith('lgb_'):
   from lgb_features import features
   models=pickle.load(open(ROOT/('lgb_full_'+name[4:]+'.pkl'),'rb'));ans={}
   for f,model in models.items():
    rr=[(i,r) for i,r in enumerate(records) if r['frequency']==f];xx=[];ss=[]
    if not rr:continue
    for i,r in rr:
     x,s=features(r['y'],r['horizon'],r['season_length'],r['category'],f);xx.append(x);ss.extend([s]*r['horizon'])
    pr=model.predict(np.concatenate(xx),num_threads=1)
    if config.get('lgb_targets',{}).get(name[4:],'log')=='log':pr=np.exp(np.clip(pr,-10,10))
    pr=np.maximum(pr*np.array(ss),0);off=0
    for i,r in rr:ans[i]=pr[off:off+r['horizon']];off+=r['horizon']
   extras[name]=ans
 with open(a.output,'w',newline='') as out:
  w=csv.writer(out,lineterminator='\n');w.writerow(['origin_id','series_id','step','prediction'])
  for i,r in enumerate(records):
   pp=cache['pred'].get(key(r));sn=cache['names']
   if pp is None:
    from stat_models import predict,NAMES
    pp=predict(r['y'],r['horizon'],r['season_length']);sn=NAMES[:]
    if 'arima' in names:
     from stat_more import predict as more,NAMES as MN
     pp=np.concatenate([pp,more(r['y'],r['horizon'],r['season_length'])]);sn+=MN
   lookup={n:pp[j] for j,n in enumerate(sn)};lookup.update({n:d[i] for n,d in extras.items()});preds=np.array([lookup[n] for n in names])
   ww=config['weights'][r['frequency']];ww=ww.get(r['category'],ww['__global__']) if isinstance(ww,dict) else ww
   if gates:
    x,_=gate_features(r,preds);ws=[]
    for info,model in gates:
     gx=np.concatenate([x,local_cache[key(r)]]) if info.get('local',False) else x
     xx=np.clip((gx-info['mu'])/info['std'],-5,5)
     with torch.no_grad():
      tx=torch.tensor(xx[None,:],dtype=torch.float32);tp=torch.tensor(info['prior'][r['frequency']][None,:],dtype=torch.float32)
      wg=model(tx,tp,torch.tensor([r['horizon']],dtype=torch.float32)).numpy()[0,:,:r['horizon']] if info.get('horizon',False) else np.repeat(model(tx,tp).numpy()[0,:,None],r['horizon'],axis=1)
     ws.append(wg)
    ww=np.average(np.stack(ws),axis=0,weights=config.get('gate_weights_by_frequency',{}).get(r['frequency'],config.get('gate_weights')))
   pr=(np.array(ww)*preds).sum(0) if np.ndim(ww)==2 else np.array(ww)@preds
   for j,v in enumerate(pr):w.writerow([task['origin_id'],r['series_id'],j+1,float(v)])
if __name__=='__main__':main()
