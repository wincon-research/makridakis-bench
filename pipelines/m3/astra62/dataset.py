from experts import *
from common import *
import os,sys
# pad expert sequences with their final step when horizon is shorter
def generate(rs,training=False,rev=False,spacing=2,aug=False):
    X=[];P=[];Y=[];S=[];A=[];W=[];rng=np.random.default_rng(12345)
    for r in rs:
        yr=r['y'];h=r['horizon'];n=len(yr)
        starts=list(range(n-1,2,-spacing))[::-1] if training else [n]
        for t in starts:
            y=yr[:t];z=yr[t:t+h]
            p,f,s,a=features(y,r)
            X.append(f);P.append(np.pad(p,((0,18-h),(0,0)),mode='edge'))
            Y.append(np.pad(np.arcsinh(z/(a*.075))-np.arcsinh(y[-1]/(a*.075)),(0,18-len(z)),constant_values=np.nan))
            S.append(s);A.append(a);W.append(1/np.sqrt(max(5,n-h)))
    return tuple(np.array(l,np.float32) for l in (X,P,Y,S,A,W))
def data(rs,fold,kind='tr',spacing=2):
    cache='/tmp/m3cache';os.makedirs(cache,exist_ok=True);path=f'{cache}/data_{fold}_{kind}_{spacing}.npz'
    if os.path.exists(path):return tuple(np.load(path).values())
    vs=split(rs,fold)
    if kind=='rev':vs=[dict(r,y=r['y'][::-1]) for r in vs]
    if kind=='agg':
        vs2=[]
        for r in vs:
            y=r['y'];m=r['season_length']
            for rate in ({4:[4],12:[3,12]}.get(m,[])):
                if len(y)//rate<7:continue
                yr=np.mean(y[len(y)%rate:].reshape(-1,rate),1);s=m//rate
                vs2.append(dict(r,y=yr,season_length=s,frequency='QUARTERLY' if s==4 else 'YEARLY',horizon=8 if s==4 else 6))
        vs=vs2
    out=generate(vs,kind!='val',spacing=spacing)
    import shutil
    if shutil.disk_usage(cache).free>sum(x.nbytes for x in out)+128*1024**2:np.savez(path,*out)
    return out
if __name__=='__main__':
    rs=load();fold=int(sys.argv[1])
    for k in sys.argv[2:]:
        import time;t=time.time()
        a=data(rs,fold,k)
        print(k, a[0].shape,time.time()-t,flush=True)
