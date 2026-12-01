import numpy as np
from scipy.special import ndtr
from local import seasonal,decomp,robust_line
def fit_mix(x,w,K):
 # Empirical Bayes density for a log order total; preserve narrow regimes but avoid zero-width atoms.
 n=len(x);x0=np.average(x,weights=w);scale=np.sqrt(np.average((x-x0)**2,weights=w))+.001
 m=np.quantile(x,(np.arange(K)+.5)/K);sd=np.full(K,max(.004,scale/K**.48));pi=np.full(K,1/K)
 for it in range(30):
  r=np.exp(-np.minimum(100,((x[:,None]-m)/sd)**2*.5))*pi/sd;r/=r.sum(1,keepdims=True)
  rw=r*w[:,None];nn=rw.sum(0);pi=(nn+.3)/(w.sum()+.3*K)
  mu=(rw.T@x+.22*x0)/(nn+.22)
  vv=np.sum(rw*(x[:,None]-mu)**2,axis=0)
  sd=np.sqrt((vv+1.15*(scale/K**.65)**2+.00002)/(nn+1.15));sd=np.maximum(.002,sd)
  if np.max(abs(m-mu))<.00003*scale:break
  m=mu
 return m,sd,r,pi
def optm(mu,sd,prob):
 q=prob*np.exp(-mu+.5*sd**2);q/=q.sum(1,keepdims=True);c=mu-sd**2;lo=np.min(c-4*sd,axis=-1);hi=np.max(c+4*sd,axis=-1)
 for _ in range(17):
  mid=(lo+hi)*.5;below=(q*ndtr((mid[:,None]-c)/sd)).sum(1)<.5;lo=np.where(below,mid,lo);hi=np.where(below,hi,mid)
 return (lo+hi)*.5
def order_set(y,s,h):
 z,t,idx,e=decomp(y,s);ss,f,noise=seasonal(z,t,idx,e,s,3.);n=len(z)
 out={};u=np.arange(1,h+1);phase=(n+u-1)%s;tt=(t-n+1)/s;U=u/s
 a,b=robust_line(tt,z-ss[idx],2.**(tt/1.4));a2,b2=robust_line(tt,z-ss[idx],2.**(tt/3.));bt=np.clip(.55*b+.45*b2,-1.3,1.3)
 ss*=max(.6,f)
 for typ in ['raw','flat','trend']:
  x=z if typ=='raw' else z-ss[idx];base=np.zeros(h) if typ=='raw' else ss[phase]
  if typ=='trend':x=x-bt*tt;base=base+bt*(-np.expm1(-.65*U))/.65
  x0=np.median(x);x=x-x0
  # latent level mixture (small recurring / batch / exceptional order states)
  mm=[];sig=[];pr=[];resp=[]
  for K,prk in [(2,.35),(4,.40),(6,.25)]:
   m,sd,r,pi=fit_mix(x,2.**(tt/4.),K);mm+=list(m);sig+=list(sd);pr.append(prk);resp.append(r)
  mm=np.array(mm);sig=np.array(sig)
  for hl in [.6,2.5,7.]:
   for prior in [1.,4.]:
    prbs=[]
    for pk,r in zip(pr,resp):
     K=r.shape[1];w=2.**(tt/(hl+1.e-7))
     hist=np.average(r,weights=w,axis=0)
     # discrete latent persistence learned from past adjacent periods. Its influence decays with horizon.
     M=(r[:-1].T*w[:-1])@r[1:]+2*hist+.02
     M/=M.sum(1,keepdims=True);last=r[-1];post=[]
     for step,k in enumerate(phase):
      last=last@M
      dist=np.minimum(abs(idx-k),s-abs(idx-k))
      localw=2.**(tt/(hl*1.5+.6))*np.where(dist==0,1.,np.where(dist==1,.10,.0))
      priorp=.8*hist+.2*last
      counts=localw@r+prior*priorp;post.append(pk*counts/counts.sum())
     prbs.append(np.array(post))
    pb=np.column_stack(prbs)
    mu=np.broadcast_to(mm,(h,len(mm)));q=optm(mu,sig[None,:],pb)
    out['ord_%s_%g_%g'%(typ,hl,prior)]=np.exp(base+x0+q)
 return out
