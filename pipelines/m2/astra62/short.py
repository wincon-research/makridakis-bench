import numpy as np
from local import decomp,seasonal,robust_line
from season2 import smoothseason
def short_adjust(y,s,h,base):
 z,t,idx,e=decomp(y,s);ss,fac,noise=seasonal(z,t,idx,e,s,2.3);x=z-ss[idx];n=len(y);u=np.arange(1,h+1)
 # estimate a finite distributed-lag filter for transitory noise; regularize increments toward local level.
 dif=np.diff(x)
 if n<12:return base
 p=min(6,max(2,s//2));A=np.stack([dif[p-i:-i] for i in range(1,p+1)],axis=1);tar=dif[p:]
 sc=max(.001,np.median(abs(dif-np.median(dif)))*1.48);w=np.exp2((np.arange(len(A))+1-len(A))/(s*3.))
 A=np.clip(A,-3*sc,3*sc);tar=np.clip(tar,-3*sc,3*sc)
 if len(y)>s:gr=np.median(x[s:]-x[:-s])/s
 else:gr=np.mean(tar)
 gr=np.clip(gr,-sc,sc);A=A-gr;tar=tar-gr
 reg=np.diag(3.+np.arange(p))*sc**2
 # independent level noise implies negative lagged difference coefficients
 prior=np.array([-(p-i)/(p+1)*.65 for i in range(p)])
 b=np.linalg.solve((A.T*w)@A+reg,(A.T*w)@tar+reg@prior)
 ds=list(dif[-p:]);lv=x[-1];res=[];e2=np.mean((tar-A@b)**2)
 for i in range(h):
  dx=np.clip((np.array(ds[-p:][::-1])-gr)@b+gr,-sc*2,sc*2);lv+=dx;ds.append(dx)
  res.append(lv)
 pred=np.array(res)+ss[(n+u-1)%s]-.55*min(.6,e2)
 blend=(.50*np.exp(-(u-1)/(s*.38)))
 return np.exp(np.log(base)+blend*np.clip(pred-np.log(base),-.55,.55))
