import os,numpy as np,torch,copy,math
from numba import njit,prange
from data import cached
from meta import mkidx,Selector,evalnet
ROOT=os.path.dirname(os.path.abspath(__file__))
@njit(cache=True)
def medseason(z,s):
 n=len(z);ss=np.zeros(s)
 if s==1 or n<2*s:return ss
 a=np.zeros(n)
 # robust local detrending relative to two-sided within-cycle means
 cp=np.empty(n+1);cp[0]=0.;cp[1:]=np.cumsum(z)
 for i in range(n):
    k=max(0,min(n-s,i-s//2));a[i]=z[i]-(cp[k+s]-cp[k])/s
 for j in range(s):ss[j]=np.median(a[j::s][-16:])
 ss-=ss.mean();power=(ss*ss).mean();noise=np.median(np.abs(a-ss[np.arange(n)%s]))**2
 return ss*max(0.,1-noise/(min(15.,n/s)*power+1e-12))
@njit(cache=True)
def compute_one(y,h,s,cat):
 n=len(y);y=y[-min(n,max(240,s*20)):];n=len(y);last=y[-1];t=np.arange(1,h+1)
 dy=np.diff(y);sd=np.mean(np.abs(y[s:]-y[:-s])) if n>s else np.mean(np.abs(dy));typ=(np.mean(np.abs(dy))+.003*abs(last)+.001);sig=max(.003,(.50*np.mean(np.abs(dy[-2*h:]))+.25*np.mean(np.abs(dy))+.25*sd)/max(1.,abs(last))*min(2.8,np.sqrt(h)))
 A=np.zeros((60,h),np.float32);F=np.empty(240,np.float32);i=0;j=0
 for v in (float(cat),float(n),np.log1p(last),np.mean(y)/max(last,1.),np.log(sig),sd/(abs(last)+.01),typ/(abs(last)+.01),np.mean(dy==0),np.mean(dy>0),np.max(np.abs(dy))/typ):
    F[i]=v;i+=1
 for trans in (0,1,2):
    offset=0. if trans<2 else np.min(y)-max(np.std(y)*.6,.08*last)
    z=y.copy() if trans==0 else np.log(np.maximum(y-offset,.001))
    z=z-z[-1];ds=np.mean(np.abs(np.diff(z)))+.0005*(abs(last) if trans==0 else 1.)+.0000001
    z=z/ds;ss=medseason(z,s);q=z-ss[np.arange(n)%s];pat=np.array([ss[(n+r)%s] for r in range(h)])
    F[i]=np.std(ss);i+=1
    for k in (4,h+1,2*h,4*h,n):
        k=min(n,k);u=q[-k:];m=max(1,k//3)
        d1=(u[m:]-u[:-m])/m;d2=(u[2*m:]-u[:-2*m])/(2*m)
        # Siegel-like robust slope and one-sided local extrapolation
        slope=.55*np.median(d2)+.45*np.median(d1);med=np.median(u);lev=np.median(u+slope*np.arange(k-1,-1,-1))
        late=np.median(d1[-max(1,len(d1)//2):]);early=np.median(d1[:max(1,len(d1)//2)])
        a=np.clip((late-early)/(k*.62),-.16,.16) if False else min(.16,max(-.16,(late-early)/(k*.62)))
        noise=np.median(np.abs(u+slope*np.arange(k-1,-1,-1)-lev));v=np.sort(u)
        for val in (med,slope,late,early,lev,noise,v[k//4],v[3*k//4],np.mean(u),u[-1]-lev):
            F[i]=val;i+=1
        for m2 in range(3):
            if m2==0:out=med+pat
            elif m2==1:out=.6*lev+.4*q[-1]+slope*t*.978**t+pat
            else:out=.65*q[-1]+.35*lev+(late*t+.25*a*t*t)*.955**t+pat
            if trans>0:fc=offset+(last-offset)*np.exp(np.maximum(-2.,np.minimum(2.,out*ds)))
            else:fc=last+out*ds
            A[j]=np.log(np.maximum(.05,fc/max(.001,last)))/sig;j+=1
    if trans==1:
        for level in (.3,.5,.7):
            k=min(n,max(6,h*2));u=q[-k:];qlev=np.sort(u)[int((k-1)*level)]
            out=qlev+pat;A[j]=(out*ds)/sig;j+=1
        # evidence from incomplete prior rolling origins (only earlier observations)
        for k in (max(2,h//2),h,2*h):
            end=n-k
            if end<4:F[i:i+5]=0.;i+=5;continue
            aa=q[max(0,end-2*h):end];b=q[end:end+min(h,k)];m=len(b);slope=(aa[-min(3,len(aa)):].mean()-aa[:min(3,len(aa))].mean())/max(1,len(aa)-3)
            for val in (np.mean(b-aa[-1]),np.mean(np.abs(b-aa[-1])),np.mean(np.abs(b-np.median(aa))),np.mean(np.abs(b-aa[-1]-slope*np.arange(1,m+1))),np.mean(b-aa[-1]-slope*np.arange(1,m+1))):
                F[i]=val;i+=1
 # selected lags/periodicity and dispersion of slope curvature
 for k in range(1,17):F[i]=(y[max(0,n-1-k)]-last)/typ;i+=1
 return F[:i],np.maximum(-30.,np.minimum(30.,A[:j])).astype(np.float32),sig,sd
@njit(cache=True,parallel=True)
def batch(y,st,n,obs,idx,ends,h,s,cat):
 k=idx[0];f,a,_,_=compute_one(y[st[k]:st[k]+ends[0]],h,s,cat[k]);N=len(idx)
 X=np.empty((N,len(f)),np.float32);A=np.empty((N,len(a),h),np.float32);M=np.empty((N,4),np.float32);Y=np.zeros((N,h),np.float32)
 for i in prange(N):
    k=idx[i];e=ends[i];z=y[st[k]:st[k]+e];f,a,sig,sd=compute_one(z,h,s,cat[k]);X[i]=f;A[i]=a;M[i,0]=z[-1];M[i,1]=sig;M[i,2]=sd;M[i,3]=min(h,obs[k]-e)
    for j in range(min(h,n[k]-e)):Y[i,j]=y[st[k]+e+j]
 return X,A,M,Y
def make(d,idx,ends,off):
 n=d['lens'];return batch(d['y'].astype('float64'),n.cumsum()-n,n,n-off,idx,ends,d['h'],d['s'],d['cats'])
def specpred(d,net,off=0):
 dev=next(net.parameters()).device;n=d['lens'];res=[]
 for idx in np.array_split(np.arange(len(n)),1+len(n)//6000):
    val=[torch.as_tensor(v,device=dev) for v in make(d,idx,n[idx]-off,off)];res.append(evalnet(net,val))
 return np.concatenate(res)
def train(g,full,seed,iters,deep=1):
 from evalmodels import get,evaluate
 torch.manual_seed(seed);torch.set_num_threads(1);torch.set_float32_matmul_precision('high');d=cached(g);h=d['h'];n=d['lens'];N=len(n);off=0 if full else h*deep
 if off and deep>1:
    good=n-off>=5;st=n.cumsum()-n;d['y']=np.concatenate([d['y'][st[i]:st[i]+n[i]] for i in np.where(good)[0]]);d['lens']=n[good];d['cats']=d['cats'][good];n=d['lens'];N=len(n)
 rep=max(5,min(90,180000//N));idx,e=mkidx(d,off,rep,seed)
 vs=[]
 for ii in np.array_split(np.arange(len(idx)),1+len(idx)//10000):
    v=[torch.from_numpy(t).cuda() for t in make(d,idx[ii],e[ii],off)];v[1]=v[1].half();vs.append(v)
 X,A,M,Y=[torch.cat(x) for x in zip(*vs)];del vs
 cfg=dict(i=X.size(1),na=A.size(1),h=h,w=160,anchor=False);net=Selector(cfg).cuda();xx=X.asinh();net.mu.copy_(xx.mean(0));net.sigma.copy_(xx.std(0).clamp_min(.12));del xx
 ema=copy.deepcopy(net);pp=list(net.parameters());ep=list(ema.parameters());opt=torch.optim.AdamW(pp,lr=.0008,fused=True,weight_decay=.01);best=1e15
 if off:
    val=[torch.from_numpy(x).cuda() for x in make(d,np.arange(N),n-off,off)];ys=val[3].cpu().numpy();ss=val[2][:,2].cpu().numpy()
 for it in range(1,iters+1):
    b=torch.randint(len(X),(640,),device='cuda');m=M[b];y=Y[b];mask=torch.arange(h,device='cuda')[None]<m[:,3:4]
    z,b0=net(X[b],A[b].float(),m)
    def loss(z):
        pr=(z*m[:,1:2]).clamp(-3,3).exp()*m[:,0:1];er=(pr-y).abs();l=2*er/(pr.abs()+y.abs()).clamp_min(.001)/.14+er/(m[:,2:3]+.0015*m[:,0:1]+.001)/1.9
        return ((l*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
    ls=loss(z)+.24*loss(b0);opt.zero_grad(set_to_none=True);ls.backward();torch.nn.utils.clip_grad_norm_(pp,1.5);opt.step()
    for p in opt.param_groups:p['lr']=.00006+.0007*(1+math.cos(math.pi*it/iters))*.5
    with torch.no_grad():torch._foreach_lerp_(ep,pp,max(.009,1/(it+1)))
    if it%500==0 or it==iters:
        if off:
            pr=evalnet(ema,val);v=evaluate(ys,pr,ss);score=v[0]/14+v[1]/1.9;print(g,'special',deep,it,v,flush=True)
        else:score=-it
        if score<best:
            best=score;tag=f'{g}_spec_{seed}'+('_full' if full else ('_early' if deep>1 else ''));torch.save((cfg,ema.state_dict()),ROOT+'/models/'+tag+'.pt')
            if off and deep==1:np.save('/tmp/research/'+tag+'.npy',pr)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--groups',nargs='+',default=['YEARLY','MONTHLY','QUARTERLY']);p.add_argument('--full',action='store_true');p.add_argument('--seed',type=int,default=452);p.add_argument('--deep',type=int,default=1);p.add_argument('--iters',type=int,default=2000);a=p.parse_args()
 for g in a.groups:train(g,a.full,a.seed,a.iters,a.deep)
