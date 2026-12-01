import numpy as np
from scipy.special import expit
from local import decomp,seasonal,robust_line
from season2 import smoothseason
from structural import fitss
from changepoint import change_set
from strategy import wmix
def positive_cast(y,s,h):
 n=len(y);ss=fitss(y,s,h)[0];z,t,idx,e=decomp(y,s);sf,fac,sig=seasonal(z,t,idx,e,s,3);x=z-sf[idx];u=np.arange(1,h+1)/s;tt=(t-n+1)/s
 a,b=robust_line(tt,x,2**(tt/.8));a1,b1=robust_line(tt,x,2**(tt/2));a2,b2=robust_line(tt,x,2**(tt/7))
 sl=.32*b+.41*b1+.27*b2;lv=np.average(x-tt*sl,weights=2**(tt/.34));sp=smoothseason(y,s,h)['phase_mix']
 dl=np.clip(sl*(-np.expm1(-.55*u))/.55,-1.2,1.4);tr=np.exp(lv+sp+dl-.5*sig**2);fl=np.exp(np.average(x,weights=2**(tt/.35))+sp-.75*sig**2)
 return {'zt':ss['ss_log_1_0.75']**.65*ss['ss_raw_1_0.75']**.35,'tr':tr,'fl':fl}
def balances_cast(Y,s,h,ref=None):
 # Positive simplex: separate category total from centered log-ratios; enforce closure within each partition.
 Y=np.maximum(Y,1e-10);n,K=Y.shape;total=Y.sum(1);prop=Y/total[:,None]
 F=[];ratio=prop/np.maximum(1-prop,1.e-6)
 Z=positive_cast(total,s,h);zt=Z['zt']**.50*Z['tr']**.36*Z['fl']**.14
 if ref is None:ref=zt
 m=np.arange(n)/s;u=np.arange(1,h+1)/s
 for j in range(K):
  v=ratio[:,j];P=positive_cast(v,s,h);loge=np.log(v);z,t,idx,e=decomp(v,s);ss,fac,noise=seasonal(z,t,idx,e,s,3)
  x=z-ss[idx];tt=m-m[-1]
  a,b=robust_line(tt,x,2**(tt/.7));a1,b1=robust_line(tt,x,2**(tt/2.5));a2,b2=robust_line(tt,x,2**(tt/6.))
  # A product's market-share slope typically reverts toward zero. Let a persistent new regime update the current share.
  dr=np.clip(.5*b+.38*b1+.12*b2,-1.7,1.7)
  cp=change_set(v,s,h)['cp_2.5_1.2_1'];level=np.average(x-dr*tt,weights=2**(tt/.21))
  l=level+ss[(n+np.arange(h))%s];lp=l+dr*(1-np.exp(-1.35*u))/1.35
  odds=P['zt']**.38*cp**.22*np.exp(.28*lp)*P['fl']**.12
  F.append(np.stack([expit(np.log(odds)),expit(np.log(P['zt'])),expit(.60*np.log(P['fl'])+.4*lp),expit(np.log(P['tr']))]))
 F=np.stack(F,axis=-1);F/=F.sum(-1,keepdims=True)
 return np.stack([F[0]*ref[:,None], F[1]*ref[:,None],F[2]*ref[:,None],F[0]*zt[:,None],F[3]*zt[:,None]])
def group_balances(rows,ps):
 out=[dict() for r in rows];desc={r['descr']:i for i,r in enumerate(rows)};names=['bal_mix','bal_ss','bal_slow','bal_alt','bal_tr']
 # Units: exploit literal nesting in automotive deliveries, going industry -> company -> division -> models.
 def separate(ii,parent,rf):
  rr=[rows[j] for j in ii];a=rows[parent];s,h=a['season_length'],a['horizon'];n=min([len(r['y']) for r in rr]+[len(a['y'])]);Y=np.stack([r['y'][-n:] for r in rr],1)
  res=a['y'][-n:]-Y.sum(1)
  if n<=s+1 or np.quantile(res,.1)<=0:return
  pred=balances_cast(np.column_stack([Y,np.maximum(.1*np.median(res),res)]),s,h,rf)
  for k,v in zip(names,pred):
   for j,col in enumerate(ii):out[col][k]=v[:,j]
 car=[i for i,r in enumerate(rows) if r['descr']=='Car model retail deliveries']
 if car:
  try:
   i,j,k=[desc[x] for x in ['Industry retail deliveries','Company retail deliveries','Division retail deliveries']]
   separate([j],i,ps[i]);cr=ps[j]**.50*out[j]['bal_mix']**.50
   separate([k],j,cr);dv=ps[k]**.45*out[k]['bal_mix']**.55
   separate(car,k,dv)
  except KeyError:pass
 # Build normalized pseudo-totals for sister commodities with disguised units, and for paper shipments.
 # Long established product and industry series remain available for the full prefix.
 groups={}
 for i,r in enumerate(rows):
  if r['sector']=='paper':grp=r['horizon']
  elif r['sector']=='pharmaceutical':
   if r['descr'].startswith('Industry'):grp='market'
   elif r['descr'].startswith('Commodity'):grp='commodities'
   else:grp='pharmgroup'
  else:continue
  groups.setdefault(grp,[]).append(i)
 for key,ii in groups.items():
  if len(ii)<2:continue
  r=rows[ii[0]];s=r['season_length'];h=r['horizon']
  for sub in [ii,[j for j in ii if len(rows[j]['y'])>min(len(rows[k]['y']) for k in ii)]]:
   if len(sub)<2:continue
   n=min(len(rows[i]['y']) for i in sub)
   if n<s+2:continue
   Y=np.stack([rows[i]['y'][-n:] for i in sub],1);sc=np.mean(Y[-s:],axis=0);Y/=sc;rf=sum(ps[i]/a for i,a in zip(sub,sc))
   pred=balances_cast(Y,s,h,rf)*sc
   for k,v in zip(names,pred):
    for j,i in enumerate(sub):out[i][k]=v[:,j] if k not in out[i] else np.sqrt(v[:,j]*out[i][k])
 for p,d in zip(ps,out):
  for k in names:d.setdefault(k,p)
 return out
