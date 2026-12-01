import os,torch,numpy as np
from cross import latent_groups,pack
from neural import Model,Data,predict
ROOT=os.path.dirname(os.path.abspath(__file__))
def native(d,off,names):
 ii,zs,loc=latent_groups(d,off);N=len(ii);h=d['h']
 if not N:return ii,np.zeros((0,h))
 actual=[z.copy() for z in zs];k=loc.max()+1;blocks=[]
 while sum(v.shape[1] for v in blocks)<k:
    out=[]
    for name in names:
        c,st=torch.load(os.path.join(ROOT,name),map_location='cpu',weights_only=True)
        dp=pack(zs,d['cats'][ii],c['h'],c['s']);td=Data(dp,'cuda' if torch.cuda.is_available() else 'cpu')
        net=Model(c).to(td.device);net.load_state_dict(st);out.append(predict(net,td))
    p=np.mean(out,axis=0);blocks.append(p)
    zs=[np.r_[z,v] for z,v in zip(zs,p)]
 p=np.concatenate(blocks,axis=1);res=p[np.arange(N)[:,None],loc.clip(0)]
 for j,z in enumerate(actual):
    m=loc[j]<0;res[j,m]=z[loc[j,m]]
 return ii,res
if __name__=='__main__':
 from data import cached
 from evalmodels import get,evaluate
 d=cached('MONTHLY');ii,p=native(d,d['h'],['models/QUARTERLY_base_123.pt','models/QUARTERLY_long_456.pt','models/QUARTERLY_log_234.pt'])
 z=np.load('/tmp/research/MONTHLY_cross.npz');b=np.load('/tmp/research/gatepred_MONTHLY.npy')
 print(ii.size,evaluate(get('MONTHLY')[0][ii],p,get('MONTHLY')[1][ii]),'base',evaluate(get('MONTHLY')[0][ii],b[ii],get('MONTHLY')[1][ii]),flush=True);np.savez('/tmp/research/MONTHLY_native.npz',idx=ii,pr=p)
