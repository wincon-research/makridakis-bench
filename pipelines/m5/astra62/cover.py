from data import *
from occupancy import forecast_ex
from inventory import filt,smooth
from scipy.special import logit,expit
import scipy.linalg as la
import lightgbm as lgb
import time
class Covers:
 def __init__(self,d,af,mu,sm=None,g=None):
  self.d=d;self.r=r=d.y.shape[1]%7;self.K=d.y.shape[1]//7;n=len(af);self.g=grouping(d,[3,1]) if g is None else g;self.mat=gmat(self.g)
  self.z=af[:,r:].reshape(n,-1,7).mean(2);self.u=mu[:,r:].reshape(n,-1,7).mean(2)
  # fitting target based on smoothed state; every candidate training sample uses a guard between label end and cutoff.
  self.target=self.z if sm is None else sm[:,r:].reshape(n,-1,7).mean(2)
  self.week=d.y[:,r:].reshape(n,-1,7).sum(2);self.qcum=np.pad(self.z.cumsum(1),((0,0),(1,0)))
  self.vcum=np.pad((self.week>0).cumsum(1,dtype=np.float32),((0,0),(1,0)))
 def get(self,q,aug=False):
  mat=self.mat;K=self.K;c=self.qcum;cs=self.vcum;n=len(c);ww=(self.u[:,q-1]+.07)**.72
  def av(c,delta,length):b=max(q-delta,1);a=max(0,b-length);return (c[:,b]-c[:,a])/max(1,b-a)
  v=[np.ones(n,np.float32)]
  for delta,l in [(0,1),(0,2),(2,2),(4,2),(6,2),(8,4),(12,4),(16,8),(24,8),(32,8),(42,10),(48,5),(52,5),(52,12),(100,7),(104,7)]:
   v.append(av(c,delta,l))
  for delta,l in [(0,4),(4,4),(8,4),(12,4),(20,8),(48,4),(52,4)]:v.append(av(cs,delta,l))
  # The non-linearity of the remaining inactive fraction and changes in the composition
  # of inactive spells help identify a rising or falling assortment.
  for dl in [0,4,8,12]:
   a=av(c,dl,1);old=av(c,dl+4,1)
   for val in [(a<.12),(a>.94),((a>.78)&(old<.42)),((a<.42)&(old>.78))]:v.append(val)
  target=self.target[:,q:q+4] if q+4<=K else np.zeros((n,4),np.float32)
  F=np.column_stack([*v,target]).astype(np.float32)
  M=[(ww,q+6,0)]
  if aug:
   for l,ln in [(0,2),(2,2),(4,1),(4,4),(8,2),(13,2),(20,4),(28,2),(-5,2),(-12,3)]:
    if q+l+ln+1>K:continue
    a=self.week[:,q+l:q+l+ln].sum(1)>0
    M.append((ww*(.06+.94*a),max(q+6,q+l+ln+1),1))
   for l in [0,6,16]:
    if q+l+2>=K:continue
    z=self.z[:,q+l:q+l+2].mean(1)>.70
    M.append((ww*(.06+.94*z),max(q+6,q+l+3),2))
  x=[];y=[];ends=[];types=[];levels=[]
  for w,e,t in M:
   a=mat@(w[:,None].astype(np.float32)*F);p=(a[:,1:]/a[:,[0]].clip(.01)).clip(.002,.998);z=p[:,:-4];raw=logit(z);last=z[:,0];lv=raw[:,[0]]
   feat=np.column_stack([raw[:,[0,2,5,7,10]],(raw[:,1:11]-lv).clip(-2.7,2.7),(raw[:,11]-raw[:,12]),(raw[:,14]-raw[:,15]),(z[:,1:11]-last[:,None])*5.,(raw[:,16:23]-raw[:,[16]]).clip(-2,2),z[:,23:-1]*4.])
   x.append(feat);y.append((logit(p[:,-4:])-lv).clip(-2.7,2.7));levels.append(last);ends.extend([e]*len(a));types.extend([t]*len(a))
  return np.vstack(x),np.vstack(y),np.concatenate(levels),np.array(ends),np.array(types)
 def panel(self):
  z=[]
  for q in range(70,self.K+1):
   a=self.get(q,q+4<=self.K);z.append((*a,np.repeat(q,len(a[0]))))
  return [np.concatenate(w) for w in zip(*z)]
def fitforecast(panel,q,sel=.12,reg=65,rec=150,nonlinear=0):
 X,Y,L,E,typ,T=panel;ok=E<=q;te=(T==q)&(typ==0);wt=np.select([typ[ok]==1,typ[ok]==2],[sel,sel*.7],default=1.)*np.exp2((T[ok]-q)/rec);x=X[ok];y=Y[ok]
 if nonlinear:
  pp=[]
  for i in range(1):
   ds=lgb.Dataset(x,label=y.mean(1),weight=wt);net=lgb.train(dict(objective='regression_l2',num_leaves=12,min_data_in_leaf=270,num_threads=2,learning_rate=.04,verbosity=-1,feature_fraction=.75,max_bin=63),ds,175);pp.append(net.predict(X[te],num_threads=2))
  adj=pp[0][:,None]
 else:
  x=np.column_stack([x,np.ones(len(x))]);xt=np.column_stack([X[te],np.ones(te.sum())]);bet=la.solve((x.T*wt)@x+np.eye(x.shape[1])*reg,(x.T*wt)@y,assume_a='pos')
  adj=xt@bet
 return expit(logit(L[te,None])+adj.clip(-1.2,1.2))
def run():
 d=read('/task',True);af,mu=filt(d);sm=smooth(af,1/125,1/40);c=Covers(d,af,mu,sm);panel=c.panel();print('cover prep',time.asctime(),flush=True)
 ps=[];ss=[]
 for j in range(0,22):
  q=c.K-4*j;w=(c.u[:,q-1]+.07)**.72;cnt=c.mat@w;truth=(c.mat@(w[:,None]*c.target[:,q:q+4]))/cnt[:,None];hist=(c.mat@(w[:,None]*c.z[:,:q]))/cnt[:,None]
  outs=[forecast_ex(hist.clip(.002,.998),7,.88,.35,28)]
  for cfg in [(.0,65,150,0),(.12,65,150,0),(.40,65,150,0),(.12,120,90,0),(.16,65,150,1)]:
   a=fitforecast(panel,q,*cfg);outs.append(np.broadcast_to(a,outs[0].shape))
  ps.append(outs)
  if j:ss.append([(np.abs(a-truth)*cnt[:,None]).sum()/cnt.sum()/4 for a in outs])
  print(j,'pred',np.round([np.average(a.mean(1),weights=cnt) for a in outs],3),'truth',np.average(truth.mean(1),weights=cnt) if j else None,'err',np.round(ss[-1],4) if j else '',flush=True)
 np.savez('/tmp/cover.npz',pred=ps,score=ss)
if __name__=='__main__':run()
