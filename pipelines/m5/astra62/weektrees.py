from latent import LatentFeats
from features import *
import lightgbm as lgb
import sys,time
def construct(f,s,o,t):
 # center of target week
 w=(t-o)//7;t=o+7*w+3;x,sc,mu,on,cal=f.get(s,o,t)
 tt=t[:,None]+ten(np.arange(-3,4));cf=f.cf[f.grp[s,None],tt]
 s0=f.ids[4,s];snap=f.snap[s0[:,None],tt]
 aux=torch.stack([w.float(),cf.mean(1),cf.amin(1),cf.amax(1),snap.float().mean(1)],1)
 return torch.cat([x,aux],1),tt,cf
def predict(f,o,model):
 p=[];cf=[]
 for st in range(0,f.n*4,65536):
  a=torch.arange(st,min(st+65536,f.n*4),device=dev);s=a//4;ov=torch.full_like(s,o);t=o+7*(a%4)
  x,tt,c=construct(f,s,ov,t);p.extend(model.predict(x.cpu().numpy(),num_threads=4));cf.append(c.cpu().numpy())
 return np.asarray(p,np.float32).reshape(f.n,4),np.concatenate(cf).reshape(f.n,28)
def train(off,out,n=2400000,its=640,seed=2040,mode=1,threads=2):
 torch.manual_seed(seed);torch.set_num_threads(1);d=read('/task',True);cut=d.y.shape[1]-off;f=LatentFeats(d,cut);done=0
 print('prep',time.asctime(),flush=True)
 while done<n:
  s,o,t=f.sample(min(n-done,96000),cut,400);x,tt,c=construct(f,s,o,t);y=f.y[s[:,None],tt];act=f.sm[s[:,None],tt]
  # forecast capacity conditional on being available, with deterministic calendar profiles removed.
  raw=y.sum(1);exp=(c*act).sum(1).clamp_min(.001) if mode else c.sum(1);target=raw/exp;weight=exp/7
  ok=(exp>.30)&(f.k[t]>=f.firstprice[s]);x=x[ok];target=target[ok];weight=weight[ok]
  if done==0:X=np.empty((n,x.shape[1]),np.float32);Y=np.empty(n,np.float32);W=np.empty(n,np.float32)
  X[done:done+len(x)]=x.cpu().numpy();Y[done:done+len(x)]=target.cpu().numpy();W[done:done+len(x)]=weight.cpu().numpy();done+=len(x)
 print('train dataset',X.shape,time.asctime(),flush=True)
 ds=lgb.Dataset(X,label=Y,weight=W,categorical_feature=[1,2,3,4,5,7,9,10,11,12],params={'num_threads':threads,'max_bin':76,'bin_construct_sample_cnt':180000}).construct();del X,Y,W
 def cb(env):
  if env.iteration%100==0:print(env.iteration,time.asctime(),flush=True)
 model=lgb.train(dict(objective='tweedie',tweedie_variance_power=1.18,learning_rate=.065,num_leaves=112,min_data_in_leaf=160,max_bin=76,num_threads=threads,force_col_wise=True,verbosity=-1,bagging_fraction=.78,bagging_freq=2,feature_fraction=.66,seed=seed),ds,its,callbacks=[cb]);model.save_model(out+'.txt')
 for oo in range(cut,min(cut+84,f.T-27),28):
  p,cf=predict(f,oo,model);np.savez('/tmp/'+os.path.basename(out)+'_'+str(oo)+'.npz',p=p,c=cf)
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],*[int(i) for i in sys.argv[3:]])
