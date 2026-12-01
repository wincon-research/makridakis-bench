import numpy as np
from local import local_set
def features(y,s,h):
 n=len(y);u=np.arange(1,h+1);phase=(n+u-1)%s
 preds,(ss,x,ab,el,bv,sf)=local_set(y,s,h,True)
 std=max(.015,(max(bv,1e-8)/.75)**.5)
 # scale includes trend amplitude to handle explosive retail launches
 scale=min(1.2,std+.35*min(abs(ab[1][1]),abs(ab[2][1]))+.1*np.std(x[-s:]))
 anchor=np.log(preds['stable_flat'])
 cands=['stable_flat','stable_react','stable_trend','stable_const','stable_damp','stable_rw','dynamic_linear','snaive','naive','base']
 P=np.stack([np.clip((np.log(preds[c])-anchor)/scale,-5,5) for c in cands],axis=-1)
 lflat=el[0][0]*.55+el[0][1]*.45
 f0=[]
 f0+=[np.log(scale),np.log(std),n/s,s/12,np.sqrt(np.mean(ss**2))/scale,sf,ss.std(),min(1.5,ab[1][1]),min(1.5,ab[2][1])]
 def fix(v):return list(np.clip(v,-8,8))
 f0+=fix([(a-lflat)/scale for a,b in ab]+[b/scale for a,b in ab])
 f0+=fix((np.quantile(x[-s:],[.1,.5,.9])-lflat)/scale)
 f0+=fix((x[np.maximum(n-1-np.arange(4),0)]-lflat)/scale)
 for k in (1,2,3,5,8,12,18,24,36,48):
    f0+=fix([(np.mean(x[-k:])-lflat)/scale])
 diff=np.diff(x);d1=abs(diff).mean()+1e-8
 for lag in [1,2,3,s]:
    if len(diff)>lag:f0+=[np.mean(diff[:-lag]*diff[lag:])/(np.mean(diff**2)+1e-12)]
    else:f0+=[0.]
 for w in [s,3*s,8*s]:
    zz=x[-w:]
    f0+=[np.std(np.diff(zz))/scale,np.mean(np.diff(zz))/scale,np.mean(np.abs(np.diff(zz)))/(np.std(zz)+std*.05)]
 origin=np.arange(n);ff=[np.broadcast_to(f0,(h,len(f0))),P,u[:,None]/s,(ss[phase]/scale)[:,None]]
 for d in (1,2,3):
    j=(n+u-1)-s*np.ceil((u-.01)/s).astype(int)-(d-1)*s
    j=np.maximum(0,j)
    ff+=[np.clip((np.log(y[j])-ss[phase]-lflat)[:,None]/scale,-6,6)]
 X=np.concatenate(ff,axis=1)
 return X.astype('f'),P.astype('f'),anchor.astype('f'),np.full(h,scale,'f')
