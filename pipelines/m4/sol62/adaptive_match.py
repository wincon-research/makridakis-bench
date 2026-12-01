import numpy as np

def learned_weights(p,w,ps,dist,length,avail,hs,fs,dis,rd,params):
    n=len(p)
    if dis is None:
        dis=np.zeros_like(w)
    elif dis.shape[1]<w.shape[1]:
        dis=np.column_stack([dis,np.zeros(n,dtype=np.float32)])
    ix=np.arange(p.shape[1])[None,None,:]
    cover=(ix<avail[:,:,None])&(ps>0.)
    pred0=np.where(cover,ps,p[:,None,:])
    ep=np.log(np.maximum(1e-15,pred0)/np.maximum(1e-15,p[:,None,:]))
    ev=np.maximum(1e-4,(rd/np.maximum(p[:,0],1e-7)))[:,None]
    env=(np.abs(ep)*cover).sum(2)/np.maximum(1,np.sum(cover,2))
    V=np.stack([
          np.ones_like(w), ((dist-.09)/.08).clip(-2,4),
          ((dist-.09)/.08).clip(-2,4)**2*.35,(np.log(np.maximum(length,8))-3.5)*.8,
          avail/np.maximum(1,hs[:,None])-.6,
          np.repeat(np.log(ev).clip(-9,1)+3.8,w.shape[1],axis=1)*.35,
          (env/ev).clip(0,7)*.44,env.clip(0,1)*2.,dis.clip(0,.5)*3.,
          *[(fs==g)[:,None]*np.ones_like(w) for g in range(6)]],2,dtype=np.float32)
    a=np.sum(V*np.asarray(params,dtype=np.float32)[None,:w.shape[1]],axis=2)
    q=w.clip(1.e-6,1.-1.e-6)
    l=np.log(q)-np.log1p(-q)+a
    return np.where(w>0.,1/(1+np.exp(-l.clip(-35,35))),0.).astype(np.float32)
