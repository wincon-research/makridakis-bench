import numpy as np,pandas as pd,json

def composition_blend(base,alternative,g,weight):
 n=int(g.max()+1);aa=np.zeros((n,base.shape[1]));bb=np.zeros_like(aa);np.add.at(aa,g,base);np.add.at(bb,g,alternative);scaled=alternative*(aa/(bb+1e-8))[g];weight=np.asarray(weight);weight=weight[:,None] if weight.ndim==1 else weight;return (1-weight)*base+weight*scaled
if __name__=='__main__':
 from data import load,Metric
 from aggregate import aggregate
 from calendar_model import agg_calendar
 from reconcile_cv import rec_sep
 y,m,cal,p=load(cache=True);g,ag,meta=aggregate(y,m);results=[]
 for cut in [28,56]:
  c=y.shape[1]-cut;metric=Metric(y,m,p,c);ap=agg_calendar(ag,cal,c,730,2,.3,28);base=.5*np.load('/tmp/research/extraswa'+str(cut)+'_val.npy')+.5*np.load('/tmp/research/direct'+str(cut)+'10_val.npy');alt=np.load('/work/rec_val.npy') if cut==28 else np.load('/tmp/research/recprev200_val.npy')
  for w in [0,.1,.25,.5,.75,1]:
   pr=rec_sep(composition_blend(base,alt,g,w)*1.02,ap,g,.5,1);s=metric.score(pr);results.append([cut,w,s]);print(cut,w,s,metric.score(pr,True)[-3:],flush=True)
 json.dump(results,open('/work/composition_cv.json','w'))
