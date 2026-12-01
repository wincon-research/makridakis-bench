"""Local model meta-features with learned mixtures and transformed-space boosting."""
import os,math,numpy as np,torch
from torch import nn
from numba import njit,prange
from stats import stat_one,ols
from data import cached
ROOT=os.path.dirname(os.path.abspath(__file__))
@njit(cache=True)
def fone(y,h,s,cat,coh,cnt):
    n=len(y);last=y[-1];logy=np.log(np.maximum(y,max(1e-6,np.mean(np.abs(y))*.00001)));a=logy-logy[-1]
    raw,ff=stat_one(y,h,s);lg,lf=stat_one(a,h,s)
    d=np.diff(y);da=np.diff(a);sd=np.mean(np.abs(y[s:]-y[:-s])) if n>s else np.mean(np.abs(d))
    ds=np.mean(np.abs(a[s:]-a[:-s])) if n>s else np.mean(np.abs(da))
    scale=max((.35*ds+.35*np.mean(np.abs(da[-min(2*h,n-1):]))+.3*np.mean(np.abs(da)))*min(h**.5,2.8),.003)
    rscale=max((.35*sd+.35*np.mean(np.abs(d[-min(2*h,n-1):]))+.3*np.mean(np.abs(d)))*min(h**.5,2.8),.003*abs(last),.0001)
    # location-scale model: log changes measured in units of expected local fluctuation
    ids=np.array([0,1,2,3,4,5,6,7,8,9,11,12])
    A=np.empty((len(ids)*2+5,h),np.float32)
    for j in range(len(ids)):
        kk=ids[j];A[j]=np.log(np.maximum(raw[kk]/max(last,1e-5),.06))/scale
        A[len(ids)+j]=lg[kk]/scale
    # stable middle-history growth, robust median slope and repeat seasonal pattern
    for j in range(h):
        lag=s-(j%s)
        his=a[max(0,n-lag)]
        sample=a[max(0,n-3*s+j%s):n:s]
        A[-5,j]=np.mean(sample)/scale if len(sample) else 0.
        trim=np.sort(a[-min(n,2*h):]);k=len(trim)//5
        A[-4,j]=trim[k:len(trim)-k].mean()/scale
        drift=.5*np.median(da[-min(len(da),h*3):])+.5*ols(a,min(n,h*4))
        A[-3,j]=(a[-min(3,n):].mean()*.25+(j+1)*drift)/scale
        A[-2,j]=np.median(a[-min(n,h):])/scale
        A[-1,j]=(lg[9,j]+np.log(max(.1,raw[9,j]/max(last,1e-5))))/(2*scale)
    A=np.maximum(-40.,np.minimum(40.,A)).astype(np.float32)
    f=np.empty(250,np.float32);i=0
    for v in (float(cat),float(coh),float(cnt),float(n),np.log1p(float(n)),last,logy[-1],sd,ds,scale,np.log(scale),rscale,sd/(abs(last)+.01),np.mean(y)/max(last,.01),np.mean(np.abs(y[:10]-np.round(y[:10]))),np.mean(np.abs(y[-20:]-np.round(y[-20:])))):
        f[i]=v;i+=1
    for j in range(12):
        den=1. if j in (0,6,9,10,11) else rscale
        f[i]=ff[j]/den;i+=1
        den=1. if j in (0,6,9,10,11) else scale
        f[i]=lf[j]/den;i+=1
    for k in (4,8,h+1,2*h,4*h,8*h,n):
        z=a[-min(k,n):]/scale;b=np.diff(z);v=np.abs(b);bmu=b.mean()
        vv=np.sort(v);avgv=np.mean(v)
        for u in (np.mean(z),np.std(z),np.min(z),np.max(z),
                  ols(z,len(z)),np.median(b),avgv,np.mean(b>0),np.mean(b==0),
                  np.max(v)/(avgv+.0001),vv[len(v)//2],vv[len(v)*3//4],
                  np.mean((b[1:]-bmu)*(b[:-1]-bmu))/(np.mean((b-bmu)**2)+.00001),
                  np.mean(np.abs(z-np.mean(z)))/(avgv+.0001)):
            f[i]=u;i+=1
    for j in range(1,25):
        f[i]=a[max(0,n-j-1)]/scale;i+=1
    for j in range(len(A)):
        f[i]=A[j].mean();i+=1
    for k in (3,5,8,12):
        z=a[:min(n,k)]/scale;b=np.diff(z)
        f[i]=np.mean(b);i+=1;f[i]=np.mean(np.abs(b));i+=1
    # correlations at seasonal lags on the differences and level residuals
    for l in (1,2,s,s*2):
        if len(da)>l+1:
            u=da[:-l];v=da[l:];corr=np.mean((u-u.mean())*(v-v.mean()))/(u.std()*v.std()+1e-12)
        else:corr=0.
        f[i]=corr;i+=1
    return f[:i],A,scale,rscale,sd
@njit(cache=True,parallel=True)
def getbatch(y,st,idx,ends,n,obs,h,s,cats,ranks,cnts):
    N=len(idx);k=idx[0];f,A,_,_,_=fone(y[st[k]:st[k]+ends[0]],h,s,cats[k],ranks[k],cnts[k])
    X=np.empty((N,len(f)),np.float32);anc=np.empty((N,len(A),h),np.float32);misc=np.empty((N,4),np.float32);Y=np.zeros((N,h),np.float32)
    for i in prange(N):
        k=idx[i];t=ends[i];z=y[st[k]:st[k]+t];f,A,scale,rscale,sd=fone(z,h,s,cats[k],ranks[k],cnts[k]);X[i]=f;anc[i]=A
        misc[i,0]=z[-1];misc[i,1]=scale;misc[i,2]=sd;misc[i,3]=min(h,obs[k]-t)
        for j in range(min(h,n[k]-t)):Y[i,j]=y[st[k]+t+j]
    return X,anc,misc,Y
def cohort(n):
    u,ct=np.unique(n,return_counts=True);rank=np.argsort(np.argsort(-ct,kind='stable'),kind='stable')
    return np.minimum(99,rank[np.searchsorted(u,n)]),ct[np.searchsorted(u,n)]
def datax(d,idx,ends,off):
    n=d['lens'];st=n.cumsum()-n;obs=n-off;rk,ct=cohort(obs)
    return getbatch(d['y'].astype('float64'),st,idx,ends,n,obs,d['h'],d['s'],d['cats'],rk,ct)
def mkidx(d,off,rep,seed):
    rng=np.random.RandomState(seed);h=d['h'];n=d['lens'];N=len(n)
    # stratified endpoints, complete and right censored examples
    a=np.tile(np.arange(N),rep);obs=n[a]-off;mn=np.minimum(6,obs-1).clip(3)
    hh=np.where(rng.rand(len(a))<.32,rng.randint(1,h+1,len(a)),h);hh=np.minimum(hh,obs-mn)
    eligible=(hh>=1);a=a[eligible];hh=hh[eligible];obs=obs[eligible];mn=mn[eligible]
    back=obs-mn-hh
    back=np.where(rng.rand(len(a))<.48,np.minimum(back,3*h+2),back)
    e=obs-hh-(rng.rand(len(a))*(back+1)).astype(int)
    return a,e
def tensors(res,device):
    X,A,M,Y=res
    return [torch.as_tensor(t,device=device) for t in (X,A,M,Y)]
class Selector(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;i,na,h,w=c['i'],c['na'],c['h'],c['w']
        self.register_buffer('mu',torch.zeros(i));self.register_buffer('sigma',torch.ones(i))
        self.cat=nn.Embedding(6,5)
        self.stem=nn.Sequential(nn.Linear(i+5,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.13))
        self.res=nn.Sequential(nn.Linear(w,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.13),nn.Linear(w,w))
        self.out=nn.Linear(w,na*2+h+3);nn.init.zeros_(self.out.bias);nn.init.normal_(self.out.weight,std=.002)
    def forward(self,X,A,M):
        cat=X[:,0].long().clamp(0,5);f=torch.asinh(X);z=((f-self.mu)/self.sigma).clamp(-6,6)
        z=self.stem(torch.cat([z,self.cat(cat)],1));z=z+.5*self.res(z);o=self.out(z);h=self.c['h'];na=self.c['na'];t=torch.arange(1,h+1,device=X.device)/h
        w=(o[:,:na,None]+t*o[:,na:2*na,None]).softmax(1)
        a=(w*A).sum(1);v=o[:,2*na:2*na+h]+o[:,-3:-2]+o[:,-2:-1]*t+o[:,-1:]*t.sqrt()
        if self.c.get('anchor'):v=.35*torch.tanh(v)
        return a+v,a
def learn(g,full,iters,seed,anchor=False):
    import copy
    from evalmodels import get,evaluate
    torch.set_num_threads(1);torch.manual_seed(seed);rng=np.random.RandomState(seed);torch.set_float32_matmul_precision('high')
    d=cached(g);n=d['lens'];h=d['h'];off=0 if full else h;N=len(n)
    rep=min(360,max(8,300000//N));idx,e=mkidx(d,off,rep,seed);print(g,'meta generating',len(e),flush=True)
    # split CPU calculation into moderate chunks; move immediately to GPU to limit RAM
    xs=[];As=[];ms=[];ys=[]
    for ar in np.array_split(np.arange(len(e)),max(1,(len(e)+19999)//20000)):
        r=tensors(datax(d,idx[ar],e[ar],off),'cuda')
        xs.append(r[0].half());As.append(r[1].half());ms.append(r[2]);ys.append(r[3])
    # numeric features can exceed FP16 range; use clipped, scaled statistics
    X=torch.cat(xs).float().nan_to_num(0.,65504.,-65504.);A=torch.cat(As);M=torch.cat(ms);Y=torch.cat(ys)
    del xs,As,ms,ys,r
    c=dict(i=X.size(1),na=A.size(1),h=h,w=192,anchor=anchor)
    net=Selector(c).cuda()
    xx=torch.asinh(X);net.mu.copy_(xx.mean(0));net.sigma.copy_(xx.std(0).clamp_min(.12));del xx
    ema=copy.deepcopy(net);p=list(net.parameters());ep=list(ema.parameters());opt=torch.optim.AdamW(p,lr=.0008,fused=True,weight_decay=.01);best=1e8
    if not full:val=tensors(datax(d,np.arange(N),n-off,off),'cuda')
    for it in range(1,iters+1):
        b=torch.randint(len(X),(768,),device='cuda');net.train();xb=X[b];a=A[b].float();m=M[b];y=Y[b];last=m[:,0:1];scale=m[:,1:2]
        # small stochastic masks of group and size metadata
        xb=xb.clone();dr=torch.rand(len(b),device='cuda')<.25;xb[dr,1:3]=torch.expm1(net.mu[1:3]);mask=torch.arange(h,device='cuda')[None,:]<m[:,3:4]
        z,b0=net(xb,a,m)
        def loss(z):
            pr=last*(z*scale).clamp(-3,3).exp();err=(pr-y).abs();sm=(2*err/(pr.abs()+y.abs()).clamp_min(.001))/.14;ma=err/(m[:,2:3]+.0015*last+.001)/1.9
            return (((sm+ma)*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
        ls=loss(z)+.2*loss(b0)
        opt.zero_grad(set_to_none=True);ls.backward();torch.nn.utils.clip_grad_norm_(p,1.5);opt.step()
        for gr in opt.param_groups:gr['lr']=min(1.,it/60)*(.00006+.00075*(1+math.cos(math.pi*it/iters))*.5)
        with torch.no_grad():torch._foreach_lerp_(ep,p,max(.008,1/(it+1)))
        if it%500==0 or it==iters:
            if full:sco=-it
            else:
                pr=evalnet(ema,val);v=evaluate(get(g)[0],pr,get(g)[1]);sco=v[0]/14+v[1]/1.9;print(g,'meta',it,v,flush=True)
            if sco<best:
                best=sco;tag=g+('_manc_' if anchor else '_meta_')+str(seed)+('_full' if full else '');torch.save((c,ema.state_dict()),ROOT+'/models/'+tag+'.pt')
                if not full:np.save('/tmp/research/'+tag+'.npy',pr)
@torch.no_grad()
def evalnet(net,val):
    X,A,M,Y=val;net.eval();res=[]
    for x,a,m in zip(X.split(1536),A.split(1536),M.split(1536)):
        z,_=net(x.clamp(-65504,65504),a,m);res.append((m[:,0:1]*(z*m[:,1:2]).clamp(-3,3).exp()).cpu().numpy())
    return np.concatenate(res)
def metapredict(d,net,off=0):
    n=d['lens'];dev=next(net.parameters()).device
    return np.concatenate([evalnet(net,tensors(datax(d,idx,n[idx]-off,off),dev)) for idx in np.array_split(np.arange(len(n)),max(1,len(n)//10000))])
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--groups',nargs='+',default=['YEARLY','MONTHLY','QUARTERLY','WEEKLY','HOURLY','DAILY']);ap.add_argument('--seed',type=int,default=66);ap.add_argument('--iters',type=int,default=3500);ap.add_argument('--full',action='store_true');ap.add_argument('--anchor',action='store_true');a=ap.parse_args()
 for g in a.groups:learn(g,a.full,a.iters,a.seed,a.anchor)
