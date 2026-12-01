import numpy as np,pandas as pd
from data import codes
class Features:
 def __init__(self,y,m,cal,p):
  self.y=y;self.m=m;self.cal=cal;self.p=p;self.ids=codes(m);self.cs=np.pad(np.cumsum(y,axis=1),((0,0),(1,0)));self.zs=np.pad(np.cumsum(y>0,axis=1,dtype=np.float32),((0,0),(1,0)));self.n=len(y)
  dt=pd.to_datetime(cal.date);self.cf=np.stack([cal.wday,dt.dt.day,cal.month,dt.dt.dayofyear,dt.dt.year-2011,dt.dt.isocalendar().week.astype(int),cal.snap_CA,cal.snap_TX,cal.snap_WI]+[pd.Categorical(cal[k].fillna('none'),categories=sorted(cal[k].fillna('none').unique())).codes for k in ['event_name_1','event_name_2','event_type_1','event_type_2']],axis=1).astype('float32')
  self.groups=[]
  for ks in [['item_id'],['store_id','dept_id']]:
   g=pd.factorize(pd.MultiIndex.from_frame(m[ks]),sort=True)[0];gy=np.zeros((g.max()+1,y.shape[1]),np.float32);np.add.at(gy,g,y);gcs=np.pad(np.cumsum(gy,axis=1),((0,0),(1,0)));self.groups.append((g,gy,gcs))
 def make(self,s,c,t):
  s=np.asarray(s);c=np.broadcast_to(c,s.shape);t=np.broadcast_to(t,s.shape);a=[];names=[]
  def add(k,v):names.append(k);a.append(np.asarray(v,dtype=np.float32))
  for j,k in enumerate(['item','dept','cat','store','state']):add(k,self.ids[s,j])
  add('horizon',t-c+1)
  for j in range(self.cf.shape[1]):add('cal'+str(j),self.cf[t,j])
  add('time',t)
  for w in [7,14,28,56,84,182,364]:
   add('mean'+str(w),(self.cs[s,c]-self.cs[s,c-w])/w)
   if w in [28,84]:add('nz'+str(w),(self.zs[s,c]-self.zs[s,c-w])/w)
  for lag in [1,2,3,7,14,21,28,35,42,56]:add('cutlag'+str(lag),self.y[s,c-lag])
  for lag in [28,35,42,49,56,364,371]:add('tlag'+str(lag),self.y[s,t-lag])
  for w in [7,28,56]:add('targetmean'+str(w),(self.cs[s,t-27]-self.cs[s,t-27-w])/w)
  for weeks in [4,8,13,26]:
   ix=c-1-(c-1-t)%7
   v=sum(self.y[s,ix-7*j] for j in range(weeks))/weeks;add('dowmean'+str(weeks),v)
  add('yearmean',(self.cs[s,t-350]-self.cs[s,t-378])/28)
  add('price',self.p[s,t]);add('price_ratio',self.p[s,t]/np.maximum(self.p[s,c-1],.01));add('price_year',self.p[s,t]/np.maximum(self.p[s,t-364],.01))
  for i,(g,gy,gcs) in enumerate(self.groups):
   gg=g[s]
   for w in [7,28,56]:add('group'+str(i)+'mean'+str(w),(gcs[gg,c]-gcs[gg,c-w])/w)
   add('group'+str(i)+'trend',(gcs[gg,c]-gcs[gg,c-28]+1)/(gcs[gg,c-28]-gcs[gg,c-56]+1))
   ix=c-1-(c-1-t)%7;add('group'+str(i)+'dow',sum(gy[gg,ix-7*j] for j in range(8))/8/((gcs[gg,c]-gcs[gg,c-56])/56+1e-3))
  self.names=names
  return np.stack(a,axis=1)
 def future(self,c):
  s=np.repeat(np.arange(self.n),28);t=np.tile(np.arange(c,c+28),self.n);return self.make(s,c,t)
