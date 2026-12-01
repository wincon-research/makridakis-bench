from common import *
def lp(n,fold):
 return np.log(np.maximum(np.load('/tmp/exp/'+n+str(fold)+'.npy'),1e-12))
def ens(fold):
 nn=['net_222_5_','net_222_20_','net_73_20_'] if fold==1 else ['net_73_20_','net_73_5_'];mix=['mix0_123_18_','mix0_123_4_','mix1_777_9_'] if fold==1 else ['mix0_123_18_','mix0_123_9_']
 return .44*np.mean([lp(n,fold) for n in nn],axis=0)+.16*lp('tree_500_',fold)+.4*np.mean([lp(n,fold) for n in mix],axis=0)
def witha(p,fold):
 z=np.load('/tmp/exp/analog'+str(fold)+'.npz');d=z['d'];a=z['p'][:,:,1]
 w=.9*np.exp(-(d/.35)**2.8)+.095*np.exp(-(d/.66)**5);return (1-w)*p+w*a
if __name__=='__main__':
 rs=records()
 for fold in (1,2):
  Y=test_arrays(rs,fold);p=ens(fold);q=witha(p,fold);score(np.exp(p),Y,rs,True);score(np.exp(q),Y,rs,True)
  zz=np.load('/tmp/exp/analog'+str(fold)+'.npz');ad=zz['d'];ap=zz['p'][:,:,1]
  for low,hi in zip([0,.001,.1,.25,.4,.55,.7],[.001,.1,.25,.4,.55,.7,1.]):
   ok=(ad>=low)&(ad<hi)&np.isfinite(Y);res=[]
   for w in (0,.15,.4,.7,1):
    v=np.exp((1-w)*p+w*ap);res.append(round(np.mean(np.abs(v[ok]/Y[ok]-1))*100,2))
   print(low,res)
