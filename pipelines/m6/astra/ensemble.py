import numpy as np,json
from scipy.optimize import minimize
from common import rps
D=np.load('/work/data.npz');v=np.arange(537,1238,5);Y=D['y'][v];preds={};tests={}
for fam in ['stat','lgb','nn']:
 P=np.load('/work/'+fam+'_preds.npz');T=np.load('/work/'+fam+'_test.npz')
 for k in T.files:
  if np.all(np.isfinite(P[k])):preds[k]=P[k];tests[k]=T[k]
preds['uniform']=np.full(Y.shape,.2);tests['uniform']=np.full((100,5),.2)
scores={k:float(rps(p,Y)) for k,p in preds.items()}
for k in sorted(scores,key=scores.get)[:30]:print(k,round(scores[k],7),[round(rps(preds[k][a:b],Y[a:b]),6) for a,b in [(0,48),(48,96),(96,141)]])
keys=['gauss_resvol60_pow1','emp_10000_100','lgb_smooth','nn_32_False_e10','nn_32_True_e10','uniform'];P=np.array([preds[k] for k in keys]);T=np.array([tests[k] for k in keys])
for fit in [slice(0,96),slice(None),slice(48,None)]:
 def fun(w):return rps(np.einsum('i,ijkl->jkl',w,P[:,fit]),Y[fit])
 opt=minimize(fun,np.ones(len(keys))/len(keys),bounds=[(0,1)]*len(keys),constraints=[{'type':'eq','fun':lambda x:x.sum()-1}],method='SLSQP',options={'ftol':1e-12,'maxiter':300})
 w=opt.x;pr=np.einsum('i,ijkl->jkl',w,P);print('FIT',fit,dict(zip(keys,w.round(4))),rps(pr,Y),[rps(pr[a:b],Y[a:b]) for a,b in [(0,48),(48,96),(96,141)]])
# Conservative family-balanced mixture, with shrinkage.
w=np.array([.2,.35,.2,.15,.1,0]);pr=np.einsum('i,ijkl->jkl',w,P);print('BALANCED',rps(pr,Y),[rps(pr[a:b],Y[a:b]) for a,b in [(0,48),(48,96),(96,141)]])
np.savez('/work/ensemble_probs.npz',p=np.einsum('i,ijk->jk',w,T),val=pr,v=v);json.dump({'models':keys,'weights':w.tolist(),'rps':float(rps(pr,Y))},open('/work/ensemble_details.json','w'),indent=2)
