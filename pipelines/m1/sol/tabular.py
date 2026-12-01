import numpy as np
from forecast import baseline
CATS=['MACRO1','MACRO2','MICRO1','MICRO2','MICRO3','INDUST','DEMOGR','FINANC','OTHER']
def features(y,h,m,cat):
 y=np.asarray(y,float);n=len(y);scale=max(np.mean(np.abs(y[-min(n,max(4,2*m)):])),1e-8);z=y/scale
 meta=[m,n,np.log1p(n),int(n>=2*m)]+[float(cat==c) for c in CATS]
 lag=[z[-1-min(k,n-1)] for k in range(48)]
 summary=[];slopes=[]
 for k in [3,4,6,8,12,18,24,36,48,10000]:
  a=z[-min(k,n):];sl=np.polyfit(np.arange(len(a)),a,1)[0] if len(a)>1 else 0
  summary.extend([np.mean(a),np.median(a),np.std(a),np.min(a),np.max(a),sl]);slopes.append(sl)
 dz=np.diff(z);summary.extend([np.std(dz),np.mean(np.abs(dz)),np.max(dz),np.min(dz),np.mean(z==0),np.mean(dz>0),z[-1]-z[0]])
 seasons=[]
 for k in range(m):
  inds=np.arange(k,n,m);rat=[]
  for i in inds:
   if i>=m//2 and i+m//2<n:rat.append(z[i]/max(np.mean(z[max(0,i-m//2):i+m//2+1]),1e-5))
  seasons.append(np.clip(np.mean(rat[-4:]) if rat else 1,.05,10))
 seasons=np.array(seasons);seasons/=max(np.mean(seasons),1e-8)
 bp=baseline(y,h,m)/scale
 out=[]
 for j in range(h):
  phase=(n+j)%m;sl=seasons[phase];sn=z[n-m+(j%m)] if n>=m else z[-1]
  past=[z[max(0,n+j-k*m)] if 0<=n+j-k*m<n else sn for k in [1,2,3]]
  pp=[j+1,(j+1)/h,(j+1)/m,(n+j)%m,np.sin(2*np.pi*phase/m),np.cos(2*np.pi*phase/m),sl,sn,bp[j]]+past
  pp.extend([z[-1]+s*(j+1) for s in slopes]);pp.extend([z[-1]+s*np.sum(.9**np.arange(1,j+2)) for s in slopes]);pp.extend([bp[j]/max(z[-1],1e-8),sn/max(z[-1],1e-8)])
  out.append(meta+lag+summary+pp)
 return np.array(out,dtype=np.float32),scale,bp

def datasets(rows,split=1):
 X=[];Y=[];W=[];B=[];VX=[];VY=[];VB=[];VS=[];ids=[]
 for i,r in enumerate(rows):
  y=np.asarray(r['y'],float);m=r['season_length'];h=r['horizon'];cut=max(5,len(y)-split*h)
  hh=min(h,len(y)-cut)
  v,s,b=features(y[:cut],hh,m,r['category']);VX.append(v);VY.extend(y[cut:cut+hh]);VB.extend(b);VS.extend([s]*hh);ids.extend([i]*hh)
  # use all available earlier rolling windows, downsample long monthly histories
  cuts=list(range(max(5,m),cut,2))
  if cut-1 not in cuts:cuts.append(cut-1)
  for t in cuts:
   hh=min(h,cut-t)
   if hh<1:continue
   x,s,b=features(y[:t],hh,m,r['category']);z=y[t:t+hh]/s
   X.append(x);Y.extend(z);B.extend(b);W.extend(1/np.maximum(z,.02))
 return np.concatenate(X),np.array(Y),np.array(W),np.array(B),np.concatenate(VX),np.array(VY),np.array(VB),np.array(VS),np.array(ids)
