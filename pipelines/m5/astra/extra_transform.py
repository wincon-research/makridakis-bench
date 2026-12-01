import numpy as np
from neural import transform as original

def transform(raw,names):
 split=names.index('extra_lag4');ids,x,b=original(raw[:,:split],names[:split]);extra=raw[:,split:].copy()
 for j,k in enumerate(names[split:]):
  if k.startswith(('extra_lag','std')):extra[:,j]=np.log1p(extra[:,j]/np.maximum(b,.2))
  elif k=='age':extra[:,j]=np.log1p(extra[:,j])/7
  elif k=='since_sale':extra[:,j]=np.log1p(extra[:,j])/5
  elif k.startswith('event'):extra[:,j]/=32
  else:extra[:,j]=np.log1p(np.maximum(extra[:,j],0))
 return ids,np.concatenate([x,extra],1),b
