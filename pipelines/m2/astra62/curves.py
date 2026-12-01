import numpy as np
from local import decomp,seasonal
from scipy.special import logsumexp
def curve_set(y,s,h):
 z,t,idx,e=decomp(y,s);ss,fac,noise=seasonal(z,t,idx,e,s,2.8)
 n=len(y);x=z-ss[idx];u=np.arange(1,h+1)/s;T=(t-n+1)/s;L=max(1.,-T[0]);tall=np.r_[T,u];fut=(n+np.arange(h))%s
 # work with partial-year blocks for likelihood of low-frequency trend, avoiding an iid assumption on each month
 B=max(1,s//4);n0=n//B
 centers=T[-n0*B:].reshape(-1,B).mean(1);xb=np.mean(x[-n0*B:].reshape(-1,B),axis=1)
 # marginalize over several classes of trend functions on the blocks
 ts=np.r_[centers,tall];cand=[]
 def add(kind,cols,prob,rel):
  # rel = prior coefficient standard deviations in absolute log units
  X=np.stack([np.ones(len(ts)),*cols],1)
  cand.append((kind,X,prob,np.array([20.,*rel])))
 add('linear',[],.10,[]);add('linear',[ts],.16,[.60])
 # concave Gompertz maturation, or exponential growth plateau
 for tau in [.7,1.4,3.,6.,14.]:
  v=(1-np.exp(np.clip(-(ts+L)/tau,-20,20)))
  add('growth',[v],.17/5,[2.5])
 for peak in [-.80*L,-.45*L,-.16*L,.15*L]:
  for tau in [.40,1.0,2.2]:
   v=-np.logaddexp(0,-(ts-peak)/tau)*tau
   add('growth',[v],.17/12,[.80])
 # Continuous trend breaks with uncertain break location; two slopes vary independently across the break.
 for at in np.linspace(-max(1.,L*.82),-min(.24,L*.12),7):
  for tau in [.12,.65]:
   b=tau*np.logaddexp(0,(ts-at)/tau)
   add('hinge',[ts-b,b],.30/14,[.50,.50])
 # Slowly changing slope; stabilize extrapolation of curvature
 v=(np.minimum(ts,0)+L/2)**2/max(1.,L)+(np.maximum(ts,0)*min(L,4.)/max(1,L))
 add('bent',[ts,v],.10,[.50,.65])
 F=np.arange(n0);out={}
 for life in [1.8,5.,15.]:
  w=2**(centers/life);W=w.sum();pred=[];scr=[];kinds=[]
  for kind,X,prior,S in cand:
   A=X[:n0];base=np.average(xb,weights=w);yy=xb-base
   # correct for outliers in the block likelihood; weak scale prior estimated on high-frequency differences
   sig=max(.006,noise*.60,np.median(abs(np.diff(xb)))*.50)
   iw=1/S**2
   G=(A.T*w)@A;Q=G+np.diag(iw*sig**2)
   b=np.linalg.solve(Q,(A.T*w)@yy);res=yy-A@b
   # one robust reweight; use Huber loss in evidence
   rscale=max(sig,np.median(abs(res))*1.48,.004);wr=w*np.minimum(1.,2.2*rscale/(abs(res)+1e-9));Gr=(A.T*wr)@A
   b=np.linalg.solve(Gr+np.diag(iw*sig**2),(A.T*wr)@yy);res=yy-A@b
   sse=w@np.where(abs(res)<2.2*rscale,res**2,4.4*rscale*abs(res)-(2.2*rscale)**2)+sig**2*(1+sum(b*b*iw))
   prob=np.log(prior)-.5*(W+1)*np.log(sse/(W+1))-.5*np.linalg.slogdet(np.eye(len(b))+G*S[:,None]*S[None,:]/max(sig**2,sse/(W+1)))[1]
   fitted=base+X[n0:]@b
   d=x-fitted[:n]
   ar=np.average(np.clip(d,np.quantile(d,.08),np.quantile(d,.92)),weights=2**(T/.28))
   # residual level as autoregressive transitory component. Dampen long projections.
   p0=fitted[n-1];slope=fitted[n:]-p0
   end=p0+ar;dv=np.clip(slope,-1.4*u**.65,1.6*u**.65)
   pred.append(np.stack([end+dv*np.exp(-dec*u)+ar*(np.exp(-u/.85)-1)*.35 for dec in [.0,.35,.90]]))
   scr.append(prob);kinds.append(kind)
  scr=np.array(scr);pred=np.array(pred)
  for knd in ['all','smooth','break']:
   who=np.arange(len(scr)) if knd=='all' else np.where(np.isin(kinds,['growth','linear'] if knd=='smooth' else ['hinge','linear','bent']))[0]
   wgt=np.exp((scr[who]-np.max(scr[who]))/1.6);wgt/=wgt.sum()
   avg=np.sum(pred[who]*wgt[:,None,None],axis=0)
   for j in [0,1,2]:out['curve_%s_%g_%d'%(knd,life,j)]=np.exp(avg[j]+ss[fut]-.60*min(.6,noise**2))
 return out
