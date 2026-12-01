import numpy as np,pandas as pd,json
from data import load,Metric
from aggregate import aggregate
from calendar_model import agg_calendar

def rec_sep(bottom,ap,g,level=1,shape=.5):
 ab=np.zeros_like(ap);np.add.at(ab,g,bottom);am=ap.mean(1,keepdims=True);bm=ab.mean(1,keepdims=True);lr=np.clip(am/(bm+1e-6),.5,2);sr=np.clip((ap/(am+1e-6))/(ab/(bm+1e-6)+1e-6),.5,2);return bottom*(lr[g]**level)*(sr[g]**shape)
if __name__=='__main__':
 y,m,cal,p=load(cache=True);g,ag,meta=aggregate(y,m);results=[]
 for offset in [56,28]:
  c=y.shape[1]-offset;metric=Metric(y,m,p,c);ap=agg_calendar(ag,cal,c,730,2,.3,28);nn=np.load('/work/nn2prev_val.npy') if offset==56 else np.load('/work/nn_val.npy');rec=np.load('/tmp/research/recprev200_val.npy') if offset==56 else np.load('/work/rec_val.npy')
  print('bias',offset,nn.sum()/y[:,c:c+28].sum(),rec.sum()/y[:,c:c+28].sum(),ap.sum()/y[:,c:c+28].sum(),flush=True)
  for rw in [0,.25,.5,.75,1]:
   base=(1-rw)*nn+rw*rec
   for lev in [0,.25,.5,.75,1]:
    for shape in [0,.25,.5,.75,1]:
     pred=rec_sep(base,ap,g,lev,shape);sc=metric.score(pred);results.append([offset,rw,lev,shape,sc])
 df=pd.DataFrame(results,columns=['cut','rec','level','shape','score']);print(df.groupby(['rec','level','shape']).score.mean().sort_values().head(30).to_string(),flush=True)
 for offset in [56,28]:print(df[df.cut==offset].sort_values('score').head(10).to_string(index=False),flush=True)
 json.dump(results,open('/work/reconcile_cv.json','w'))
