from agg2 import *
from occupancy import *
import time
class AMetric:
 def __init__(self,d,o):
  self.g=grouping(d,[3,1]);self.g0s=np.unique(self.g,return_index=True)[1]; self.m=[]
  dol=(d.price[:,d.k[o-28:o]]*d.y[:,o-28:o]).sum(1)
  for cols in LEVELS[:9]:
   g=grouping(d,cols);mat=gmat(g);y=mat@d.y[:,:o];i=np.argmax(y>0,axis=1)
   s=(np.square(np.diff(y,axis=1)).sum(1)-(i>0)*y[np.arange(len(y)),i]**2)/np.maximum(o-i-1,1);w=mat@dol;w=w/w.sum()/np.sqrt(s.clip(.001));self.m.append((gmat(g[self.g0s]),w,mat@d.y[:,o:o+28]))
 def scores(self,P):
  return np.array([np.sqrt(((gm@P-a)**2).mean(1))@w for gm,w,a in self.m])
def experiments(d):
 # 16 latest rolling origin forecasts. Compare aggregate forecasts only (first 9 levels)
 T=d.y.shape[1];configs=[('base',{},None),('extrap',{'extrap':.75},None),('fast',{'span':28,'smooth':22,'half':470,'extrap':.35},None),
 ('slow',{'span':84,'smooth':125,'half':800,'extrap':.8},None),
 ('short',{'half':300,'span':42,'smooth':100,'yearreg':1.,'eventreg':.45,'extrap':.5},None),
 ('steady',{'half':1000,'span':56,'smooth':250,'yearreg':2.,'eventreg':.25,'extrap':.5},None)]
 for w in [7,28]:
  for kind in [0,.7,1.]:
   configs.append((f'ex{w}k{kind}',{'extrap':.4,'eventreg':.55},(w,kind,1.,.72,.4)))
 scores=[];pred=[]
 for j in range(1,19):
  o=T-28*j;m=AMetric(d,o);ss=[];pp=[]
  for nm,op,ex in configs:
   p,_=fitagg(d,o,opts=op,ex=ex);ss.append(m.scores(p));pp.append(p)
  scores.append(ss);pred.append(pp)
  print(o,np.round(np.mean(ss,axis=1),3),time.asctime(),flush=True)
 np.savez('/tmp/abench.npz',score=scores,pred=pred,names=[c[0] for c in configs])
if __name__=='__main__':experiments(read('/task',True))
