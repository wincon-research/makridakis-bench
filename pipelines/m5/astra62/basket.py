from data import *
from copy import copy
from aggplus import fitagg
from scipy.ndimage import uniform_filter1d
from scipy.special import expit
def stable(d,o,mu,qbottom,p,gamma=1.):
 I=gmat(d.codes[0]);y=I@d.y[:,o-7*min(o//7,120):o];N=len(y);W=y.reshape(N,-1,7).sum(2)
 # Chainwide outages and promotions drive lumpy series that are poorly handled by a store-department trend.
 # Use historical occurrence of relative inactivity and swings, plus upcoming known repricing activity.
 ref=np.quantile(W,.80,axis=1);low=((W+.5)<.27*(ref+.5)[:,None]).mean(1)
 rec=W[:,-4:].mean(1);unc=np.std(np.log((W+1)/(ref[:,None]+1)).clip(-4,2),1)
 w=np.exp(-gamma*(1.8*low+np.maximum(0,unc-.50)*.46))
 ii=d.codes[0];w=w[ii]
 rr=((rec+.5)/(ref+.5))[ii]
 pc=d.price[:,d.k[o-1]:d.k[o+27]+1];chg=np.any(pc!=pc[:,[0]],axis=1).astype(np.float32);ich=(I@chg/np.asarray(I.sum(1)).ravel())[ii]
 # A changing price schedule and a long sales hiatus signal a departure from the smooth macro trend.
 w=w*np.exp(-gamma*(.75*chg+1.25*ich)*np.maximum(0.,1.0-rr))
 return np.asarray(w.clip(.08,1),np.float32)
def aggregate_basket(d,o,sm,mu,q,p,w):
 g=grouping(d,[3,1]);G=gmat(g);d1=copy(d);d1.y=d.y*w[:,None];wh=(mu[:,o-1]+.07)**.85*w
 cnt=(G@wh)[:,None];sp=((G@(sm*wh[:,None]))/cnt).clip(.015)
 future=((G@(q*wh[:,None]))/cnt).clip(.015)
 P,_=fitagg(d1,o,opts=dict(half=830,extrap=.45,eventreg=.22,extra=.72),ex={'scale':sp,'future':future})
 return P+G@(p*(1-w[:,None]))
def back():
 from inventory import filt,smooth
 from latcal import rec
 from bench import AMetric
 d=read('/task',True);af,mu=filt(d);T=d.y.shape[1];D=np.load('/tmp/dynlatoldback.npz')['pred'];A=np.load('/tmp/pbench.npz')['pred'];ss=[];pp=[]
 for j in range(1,14):
  o=T-28*j;met=AMetric(d,o);sm=smooth(np.ascontiguousarray(af[:,:o]),1/125,1/40);z=np.load('/tmp/latoldback_'+str(j)+'.npy');u=z[:,:,0];q=.5*z[:,:,1]+.5*rec(d,o,z,sm,mu,'ds',.9,.88,.72)/u.clip(.001)
  p=u*q
  if j<=3:
   z=np.load('/tmp/ret1_'+str(o)+'.npy');u=z[:,:,0];q=.5*z[:,:,1]+.5*rec(d,o,z[:,:,:3],sm,mu,'ds',.9,.88,.72)/u.clip(.001);p=np.load('/tmp/sel_'+str(o)+'.npy')
  w=stable(d,o,mu,q,p);P=aggregate_basket(d,o,sm,mu,q,p,w)
  base=.48*D[j-1,4]+.52*A[j-1,1];sc=[met.scores(x) for x in [base,P,.48*base+.52*P]]
  print(j,np.mean(sc,axis=1).round(4),flush=True);ss.append(sc);pp.append(P)
  if j<=3:np.save('/tmp/bask_'+str(o)+'.npy',P)
 np.savez('/tmp/baskets.npz',score=ss,pred=pp)
if __name__=='__main__':back()
