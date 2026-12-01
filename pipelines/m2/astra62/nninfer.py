import numpy as np
def nn_predict(saved,x,p):
 mu,sd,state=saved
 # Pure numpy inference, smooth expert weighting
 z=np.clip((x-mu)/sd,-4,4)
 for k in [0,3]:
  z=np.tanh(z@state['main.%s.weight'%k].T+state['main.%s.bias'%k])
 o=z@state['main.5.weight'].T+state['main.5.bias'];w=np.exp(o[:,:-1]-np.max(o[:,:-1],axis=1,keepdims=True));w/=w.sum(1,keepdims=True)
 return (w*p).sum(1)+1.2*np.tanh(o[:,-1])
