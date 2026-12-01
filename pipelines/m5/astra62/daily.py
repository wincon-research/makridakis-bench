from data import *
from calfeatures import factors,allfactors
from inventory import filt,smooth
def profile(d,o,sm,q,Cal):
 # Hierarchical empirical Bayes estimate of daily distribution given the weekly total.
 # Work within stores, pooling sparse SKU effects across locations for the same item.
 n=d.y.shape[0];h=d.h;w=min(o//7,208);start=o-7*w;T=o-start;y=d.y[:,start:o]
 gid=grouping(d,[3,1]);item=d.codes[0];Imat=gmat(item);state=d.codes[4]
 C=np.concatenate([Cal[:,start:o],factors(d,o,o+h)],1);base=C[gid];base[:,:T]*=(.02+.98*sm[:,start:o]);base[:,T:]*=(.02+.98*q)
 decay=np.exp2((np.arange(T)-T)/420.).astype(np.float32)
 weighted=(y*decay).astype(np.float32)
 tot=y.reshape(n,w,7).sum(2);cal=d.cal.iloc[start:o+h]
 def same(x):return np.broadcast_to(x[None,:],(d.snap.shape[0],len(x)))
 evt_names=sorted(set(d.cal.event_name_1.dropna())|set(d.cal.event_name_2.dropna()))
 emap={s:i+1 for i,s in enumerate(evt_names)}
 ev=cal.event_name_1.map(emap).fillna(0).values.astype(int)
 sec=(cal.date.dt.day.values-1)//7
 # factor, pseudo-observations for item and store-item shrinkage, sparsity.
 feats=[(same(cal.date.dt.weekday.values),18,62,False),(d.snap[:,start:o+h],45,100,False),
 (same(sec),45,240,False),(same(ev),4.5,1e6,True),(same(np.roll(ev,1)),9,1e6,True),(same(np.roll(ev,-1)),9,1e6,True)]
 stateix=[np.where(state==s)[0] for s in range(d.snap.shape[0])]
 avg=weighted.sum(1)/decay.sum()
 def counts(mat,f,B):
  out=np.zeros((n,B),np.float32)
  for s,ix in enumerate(stateix):out[ix]=(gmat_pre[s]@mat[ix].T).T
  return out
 pat=base.copy()
 for code,ps1,ps2,spec in feats:
  B=code.max()+1;gmat_pre=[sparse.csr_matrix((np.ones(T,np.float32),(v[:T],np.arange(T))),shape=(B,T)) for v in code]
  a=counts(weighted,code,B);hist=pat[:,:T].reshape(n,w,7);prob=hist/(hist.sum(2,keepdims=True)+1e-10)
  expect=(prob*tot[:,:,None]).reshape(n,T)*decay;ex=counts(expect,code,B)
  pri=(Imat@avg)[:,None]*ps1+4.;pw=((Imat@a+pri)/(Imat@ex+pri))[item].clip(.40,2.5)
  pri0=avg[:,None]*ps2+4
  z=(a+pri0*pw)/(ex+pri0);z=z.clip(.4,2.5)
  if spec:z[:,0]=1.
  for s,ix in enumerate(stateix):pat[ix]*=z[ix][:,code[s]]
 pred=pat[:,T:].reshape(n,-1,7);return (pred/(pred.mean(2,keepdims=True)+1.e-8)).reshape(n,h)
def blend(p,day,wt=.35):
 m=p.reshape(len(p),-1,7).mean(2).repeat(7,1)
 return p*(1-wt)+day*m*wt
def test():
 from mix import temporal
 d=read('/task',True);C=allfactors(d);af,mu=filt(d);g=grouping(d,[3,1]);T=d.y.shape[1]
 for j in [3,2,1]:
  o=T-28*j;m=Metric(d,o);z=np.load('/tmp/sel_'+str(o)+'.npy');P=np.load('/tmp/tsel_'+str(o)+'.npy');q=np.load('/tmp/ret1_'+str(o)+'.npy')[:,:,1]
  day=profile(d,o,smooth(np.ascontiguousarray(af[:,:o]),1/125,1/40),q,C)
  for b in [0,.25,.5,.85]:
   pp=blend(z,day,b);print(o,b,m.score(pp,False),end=' ');m.score(temporal(pp,P,g,.38,.7,.86))
  np.save('/tmp/day_'+str(o)+'.npy',day)
if __name__=='__main__':test()
