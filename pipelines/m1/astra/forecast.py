import os,json,argparse,csv
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','2')
import numpy as np
ROOT=os.path.dirname(os.path.abspath(__file__))
def predict_record(r):
 from stat_models import stat_predict
 weights=json.load(open(os.path.join(ROOT,'stat_weights.json')))
 return stat_predict(r['y'],r['horizon'],r['season_length'])

def baseline(y,h,m):
 y=np.asarray(y,float); n=len(y); k=min(n,max(4,2*m)); z=y[-k:]; level=np.mean(y[-min(n,m):]) if m>1 else y[-1]
 slope=np.polyfit(np.arange(k),z,1)[0] if k>2 else 0
 slope=np.clip(slope,-abs(level)*.05,abs(level)*.1)
 p=level+slope*(np.arange(1,h+1)+(min(n,m)-1)/2)*.7
 if m>1 and n>=2*m:
  ratios=[]
  for j in range(m):
   vals=[y[t]/max(np.mean(y[max(0,t-m//2):min(n,t+m//2+1)]),1e-8) for t in range(n-3*m+j,n,m) if t>=0]
   ratios.append(np.median(vals) if vals else 1)
  ratios=np.array(ratios); ratios/=max(ratios.mean(),1e-8)
  p*=np.tile(ratios,int(np.ceil(h/m)))[:h]
 return np.maximum(p,0) if np.min(y)>=0 else p

def neural_predict(X,prefix,seeds,meta=False):
 from neural_model import Net
 import torch
 torch.set_num_threads(2)
 X=X.astype('float32');pred=[]
 base=np.maximum(X[:,[163,164,166,168]].mean(1),.005) if meta else np.maximum(X[:,51],.01)
 for seed in seeds:
  c=torch.load(os.path.join(ROOT,prefix+str(seed)+'.pt'),map_location='cpu',weights_only=False)
  net=Net(X.shape[1],c['width']);net.load_state_dict(c['state']);net.eval()
  xx=torch.tensor(np.clip((X-c['mu'])/c['sd'],-8,8));bb=torch.tensor(np.log(base))
  with torch.no_grad():pred.append(net(xx,bb).numpy())
 return np.mean(pred,axis=0)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 task=json.load(open(os.path.join(a.input,'task.json')))
 rs=[json.loads(line) for line in open(os.path.join(a.input,'train.jsonl'))]
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(4) as ex: ps=list(ex.map(predict_record,rs))
 from features import features
 import lightgbm as lgb
 xs=[];sc=[]
 for r in rs:
  x,s=features(r['y'],r['horizon'],r['season_length'],r['category']);xs.append(x);sc.extend([s]*len(x))
 X=np.concatenate(xs);sc=np.array(sc);P=np.concatenate(ps)
 pn=neural_predict(X,'nn_',[1,2,4,5])*sc
 MX=np.column_stack([X,P/sc[:,None]])
 pm=(.7*neural_predict(MX,'metann_',[11,12,13,14,15],meta=True)+.3*neural_predict(MX,'metann_valid_',[11,12,13,14,15],meta=True))*sc
 b=np.maximum(MX[:,[163,164,166,168]].mean(1),.005);LX=np.column_stack([MX,MX[:,157:]/b[:,None]])
 pl=np.mean([lgb.Booster(model_file=os.path.join(ROOT,'meta_ratio_'+str(k)+'.txt')).predict(LX,num_threads=2) for k in [7,15,31]],0)*b*sc
 sw=json.load(open(os.path.join(ROOT,'stat_weights.json')));ew=json.load(open(os.path.join(ROOT,'ensemble.json')));offset=0
 with open(a.output,'w') as f:
  w=csv.writer(f);w.writerow(['origin_id','series_id','step','prediction'])
  for r,mat in zip(rs,ps):
   h=r['horizon'];sl=slice(offset,offset+h);z=np.column_stack([mat@np.array(sw[r['frequency']]),pn[sl],pl[sl],pm[sl]])
   p=z@np.array(ew[r['frequency']]);offset+=h
   for j,v in enumerate(p):w.writerow([task['origin_id'],r['series_id'],j+1,float(v)])
if __name__=='__main__':main()
