import numpy as np,json
from features import Features
class Features2(Features):
 def __init__(self,y,m,cal,p):
  super().__init__(y,m,cal,p);self.sq=np.pad(np.cumsum(y*y,axis=1),((0,0),(1,0)));self.last=np.maximum.accumulate(np.where(y>0,np.arange(y.shape[1])[None,:],-1).astype('int32'),axis=1);self.first=(y>0).argmax(1);self.none_codes={9:sorted(cal['event_name_1'].fillna('none').unique()).index('none'),11:sorted(cal['event_type_1'].fillna('none').unique()).index('none')}
 def make(self,s,c,t):
  x=super().make(s,c,t);names=self.names.copy();s=np.asarray(s);c=np.broadcast_to(c,s.shape);t=np.broadcast_to(t,s.shape);a=[]
  def add(k,v):names.append(k);a.append(np.asarray(v,dtype='float32'))
  for lag in [4,5,6,8,9,10,11,12,13]:add('extra_lag'+str(lag),self.y[s,c-lag])
  mus={w:(self.cs[s,c]-self.cs[s,c-w])/w for w in [7,14,28,56,84]}
  for w in [7,28,84]:add('std'+str(w),np.sqrt(np.maximum(0,(self.sq[s,c]-self.sq[s,c-w])/w-mus[w]**2)))
  for u,v in [(7,28),(14,56),(28,84)]:add('ratio'+str(u)+'_'+str(v),(mus[u]+.1)/(mus[v]+.1))
  add('trend28',(self.cs[s,c]-self.cs[s,c-28]+1)/(self.cs[s,c-28]-self.cs[s,c-56]+1))
  add('since_sale',np.minimum(c-1-self.last[s,c-1],365));add('age',np.where(self.cs[s,c]>0,np.maximum(0,c-self.first[s]),0))
  add('year_relative',(self.cs[s,t-350]-self.cs[s,t-378]+1)/(28*mus[28]+1))
  add('price_month',self.p[s,t]/np.maximum(self.p[s,c-28],.01));add('price_quarter',self.p[s,t]/np.maximum(self.p[s,c-91],.01))
  for lag in [-2,-1,1,2]:
   tt=np.clip(t+lag,0,len(self.cf)-1)
   for j in [9,11]:
    values=self.cf[tt,j].copy();values[(t+lag<0)|(t+lag>=len(self.cf))]=self.none_codes[j];add('event'+str(j)+'offset'+str(lag),values)
  self.names=names;return np.concatenate([x,np.stack(a,1)],1)
