import numpy as np
from common import *
from locreg import prototype
def rbf_feat(ds,ez):
 B,FX,y,C,D=prototype(ds,ez)
 S=ds[4];T=ds[-1];F=ds[0];U=ds[1]
 gate=np.concatenate([C,D*.68],axis=-1)
 # dynamic predictors: multi-scale innovations, recency, slopes and historical bias.
 x=np.concatenate([FX,np.broadcast_to(np.column_stack([F[:,[22,25,28,31,34,40,115]],np.clip(ez[1][:,[1,2,13,25],2]/S[:,None],-8,8)])[:,None,:],(*FX.shape[:2],11))],axis=-1)
 return B,np.clip(x,-9,9),y,gate.astype('float32')
def distance(v,c):
 return np.maximum(0.,np.sum(v*v,axis=-1)[:,None]+np.sum(c*c,axis=-1)[None,:]-2*v@c.T)
def train(rs,ds,ez,seed=666):
 from sklearn.cluster import MiniBatchKMeans
 B,x,y,C=rbf_feat(ds,ez);S=ds[4];I=ds[5].astype(int);T=ds[6];M=np.array([r['season_length'] for r in rs]);N=np.bincount(I,minlength=len(rs));rng=np.random.default_rng(seed)
 models={}
 for m in set(M):
  ix=np.where(M[I]==m)[0];H=max(r['horizon'] for r in rs if r['season_length']==m);w0=T[ix]**.6/N[I[ix]]**.84
  K=min(len(ix)//20,72 if m==12 else 26 if m==4 else 12)
  if K<1:continue
  model=MiniBatchKMeans(n_clusters=K,max_iter=100,batch_size=1024,n_init=2,random_state=seed).fit(C[ix],sample_weight=w0)
  centers=model.cluster_centers_;d=distance(C[ix],centers)
  coefs=[];refs=[]
  for k,c in enumerate(centers):
   dist=np.sqrt(d[:,k]);ii=np.argsort(dist)[:min(len(dist),max(450,int(len(dist)/K*6)))];sel=ix[ii]
   wk=np.exp(-.92*dist[ii])*w0[ii]*(S[sel]**.2)
   b=[];ref=[]
   for h in range(H):
    ok=np.isfinite(y[sel,h]);ids=sel[ok];X=x[ids,h];ys=np.clip(y[ids,h],-30,30);ww=wk[ok]*np.exp(np.clip(-ys*S[ids],-2.5,2.8));ww/=ww.sum()+1e-12
    cen=(ww[:,None]*X).sum(0);ref.append(cen)
    XX=np.column_stack([np.ones(len(ids),np.float32),X-cen])
    w=ww.copy();ident=np.eye(XX.shape[1])*(.12 if m==1 else .085);ident[0,0]=.002
    for j in range(4):
     wX=XX.T*w;coef=np.linalg.solve(wX@XX+ident,wX@ys)
     w=ww/np.sqrt((ys-XX@coef)**2+.20**2);w/=w.sum()+1.e-12
    b.append(coef)
   coefs.append(b);refs.append(ref)
  models['c'+str(m)]=centers;models['b'+str(m)]=np.array(coefs);models['r'+str(m)]=np.array(refs)
 return models
def rbf_pred(rs,ds,ez,model):
 B,x,y,c=rbf_feat(ds,ez);p=B.copy()
 M=np.array([r['season_length'] for r in rs])
 for m in set(M):
  if 'c'+str(m) not in model:continue
  ix=np.where(M==m)[0];cc=model['c'+str(m)];b=model['b'+str(m)];r=model['r'+str(m)];dsq=distance(c[ix],cc)
  w=np.exp(-1.9*(np.sqrt(dsq)-np.sqrt(dsq.min(1,keepdims=True))));w/=w.sum(axis=-1,keepdims=True)
  h=min(x.shape[1],b.shape[1]);pred=b[None,:,:h,0]+((x[ix,None,:h,:]-r[None,:,:h,:])*b[None,:,:h,1:]).sum(-1)
  p[ix,:h]+=np.clip((pred*w[:,:,None]).sum(1)*ds[4][ix,None],-2,2)
 return p
if __name__=='__main__':
 from makeds import data
 from metafeat import mzdata
 import sys
 for fold in map(int,sys.argv[1:]):
  rs=records();mod=train(rs,data(fold,True),mzdata(fold,True));print('rbf',fold,flush=True)
  if fold:
   p=rbf_pred(rs,data(fold,False),mzdata(fold,False),mod);np.save(f'/tmp/exp/rbf{fold}.npy',p);score(np.exp(p),test_arrays(rs,fold),rs,True)
  else:np.savez('/tmp/exp/rbf.npz',**mod)
