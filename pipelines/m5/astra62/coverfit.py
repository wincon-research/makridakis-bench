from cover import *
import numba as nb
@nb.njit(parallel=True,cache=True)
def fixedsm(af,a,b):
 n,T=af.shape;out=np.empty_like(af)
 for s in nb.prange(n):
  for t in range(T):
   k=min(t+7,T-1);v=af[s,k]
   for j in range(k-1,t-1,-1):
    x=af[s,j];prior=x*(1-a)+(1-x)*b;v=x*((1-a)*v/prior+a*(1-v)/(1-prior))
   out[s,t]=v
 return out
class Port(Covers):
 def __init__(self,d,af,mu,sm=None,which=0):
  self.which=which;super().__init__(d,af,mu,sm)
 def at(self,q):
  if self.which==0:return self.g
  v=self.u[:,max(0,q-3):q].mean(1);vc=np.digitize(v,[.32,.78,1.65,4.,11.]);return self.d.codes[1]*6+vc
 def get(self,q,aug=False):
  self.mat=gmat(self.at(q))
  return super().get(q,aug)
def fit(panel,q,sel,reg,rec):
 X,Y,L,E,typ,T=panel;ok=E<=q;wt=np.select([typ[ok]==1,typ[ok]==2],[sel,sel*.7],default=1.)*np.exp2((T[ok]-q)/rec)
 x=np.column_stack([X[ok],np.ones(ok.sum())]);y=Y[ok]
 bet=la.solve((x.T*wt)@x+np.eye(x.shape[1])*reg,(x.T*wt)@y,assume_a='pos');return bet
def weights(panel,q):
 return .50*fit(panel,q,.20,75,145)+.30*fit(panel,q,.5,72,150)+.20*fit(panel,q,.08,130,90)
def pred(model,port,q):
 X,Y,L,E,ty=port.get(q);return expit(logit(L.clip(.002,.998))[:,None]+(np.column_stack([X,np.ones(len(X))])@model).clip(-1.35,1.35))
def modify(q,gr,w,tgt,alpha=.85):
 mat=gmat(gr);cnt=(mat@w)[:,None].clip(.01);a=q.reshape(len(q),4,7).mean(2).clip(.001,.999);od=logit(a);base=(mat@(a*w[:,None]))/cnt
 target=base+alpha*(tgt-base);off=np.zeros_like(target)
 for _ in range(8):
  v=expit(od+off[gr]);pr=(mat@(v*w[:,None]))/cnt;gd=(mat@(v*(1-v)*w[:,None]))/cnt
  off+=((target-pr)/(gd+.0002)).clip(-.85,.85)
 return expit(logit(q.clip(.001,.999))+off[gr].repeat(7,axis=1).clip(-2.7,2.9)).astype(np.float32)
def adjustprob(d,af,mu,o,q,coefs):
 ps=[];targets=[]
 for j,coef in enumerate(coefs):
  c=Port(d,af,mu,None,j);k=(o-c.r)//7;target=pred(coef,c,k);gr=c.at(k);w=(c.u[:,k-1]+.07)**.72;ps.append(modify(q,gr,w,target,.94))
 return .54*ps[0]+.46*ps[1]
def train():
 d=read('/task',True);af,mu=filt(d);sm=fixedsm(af,1/125,1/40);T=d.y.shape[1];coefs=[];tests=[[] for _ in range(13)]
 for kind in [0,1]:
  c=Port(d,af,mu,sm,kind);panel=c.panel();print('fit coverage',kind,time.asctime(),flush=True);coefs.append(weights(panel,c.K))
  for j in range(1,14):
   q=c.K-j*4;coef=weights(panel,q);tests[j-1].append(coef)
 pickle.dump(coefs,open('covercoeff.pkl','wb'));pickle.dump(tests,open('/tmp/cvcover.pkl','wb'))
if __name__=='__main__':train()
