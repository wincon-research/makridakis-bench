import numpy as np,pandas as pd
from scipy import sparse
from features import Features
class Features2(Features):
 def __init__(self,y,cats,cal,prices,recursive=False):
  super().__init__(y,cats,cal,prices);self.recursive=recursive
  self.groups=[]
  for codes in [cats[:,0],cats[:,3]*10+cats[:,1],cats[:,4]*10000+cats[:,0]]:
   codes=pd.factorize(codes)[0];A=sparse.csr_matrix((np.ones(len(y),dtype='float32'),(codes,np.arange(len(y)))))
   gy=A@y;gcs=np.pad(np.cumsum(gy,axis=1,dtype='float32'),((0,0),(1,0)));self.groups.append((codes,A,gy,gcs))
 def make(self,s,t,b):
  out=super().make(s,t,b);s=np.asarray(s);b=np.broadcast_to(b,s.shape);extra=[]
  if self.recursive:
   for lag in [2,3,7,14,21]:extra.append(self.y[s,t-lag])
  for codes,A,gy,cs in self.groups:
   g=codes[s]
   vals=[]
   for w in [7,28,56,112]:vals.append((cs[g,b]-cs[g,b-w])/w)
   extra.extend(vals)
   extra.append((cs[g,t-357]-cs[g,t-371])/14)
   for w in [4,13]:
    last=t-((t-b)//7+1)*7
    v=np.zeros(len(s),dtype='float32')
    for j in range(w):v+=gy[g,last-j*7]
    extra.append(v/w)
  return np.concatenate([out,np.array(extra,dtype='float32').T],axis=1)
 def update(self,t,p):
  self.y[:,t]=p;self.cs[:,t+1]=self.cs[:,t]+p;self.c2[:,t+1]=self.c2[:,t]+p*p
  for codes,A,gy,cs in self.groups:
   gy[:,t]=A@p;cs[:,t+1]=cs[:,t]+gy[:,t]
 def predict(self,model,cut,h=28):
  if not self.recursive:return super().predict(model,cut,h)
  preds=[];s=np.arange(len(self.y))
  for t in range(cut,cut+h):
   x=self.make(s,np.full(len(s),t),np.full(len(s),t));p=model.predict(x,num_threads=6).astype('float32');self.update(t,p);preds.append(p)
  return np.array(preds).T
