import numpy as np
from stat_models import predict

def local_feature(r,p=None):
 y=np.asarray(r['y'],float);h=r['horizon'];m=r['season_length'];bh=min(max(1,h//2),max(1,len(y)-4));past=y[:-bh];truth=y[-bh:]
 if p is None:p=predict(past,h,m)
 p=p[:,:bh];scale=max(np.mean(np.abs(y[-h:])),1e-6)
 e=np.mean(200*np.abs(p-truth)/(np.abs(p)+np.abs(truth)+1e-8),1);bias=np.mean(p-truth,1)/scale
 return np.concatenate([e,bias,[bh,len(past)]])
