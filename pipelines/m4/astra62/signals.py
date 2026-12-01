"""Transfer innovations across empirically aligned peers. Indexing uses observed changes, not forecast labels."""
import os,math,time,numpy as np,torch
from torch.nn import functional as F
from numba import njit
from neural import Data
from data import cached
from cross import split,pack
@njit(cache=True)
def innovations(y,ns,s):
    inv=np.zeros(len(y),np.float32);st=0
    for n in ns:
        z=np.log(np.maximum(y[st:st+n],.001));dx=np.diff(z);base=np.zeros(s)
        for j in range(s):
            u=dx[j::s]
            if len(u)>0:base[j]=np.median(u)*(len(u)/(len(u)+4))
        a=dx.copy()
        for j in range(len(dx)):a[j]-=base[j%s]
        v=np.mean(np.abs(a))*.45+.0001
        for j in range(len(a)):
            inv[st+j+1]=np.arcsinh(a[j]/(v+.0001))
            v=.975*v+.025*min(abs(a[j]),v*8+.005)
        st+=n
    return inv
def bins(d,inv,L,cap,dev):
 n=d.n;N=d.N;cnt=(n-5).clamp(0,cap);M=int(cnt.sum().item());src=torch.arange(N,device=dev).repeat_interleave(cnt)
 step=(torch.arange(M,device=dev)-(cnt.cumsum(0)-cnt)[src]);e=n[src]-1-step
 offs=torch.arange(-L,0,device=dev);start=d.start
 def key(ii,ee):
    x=inv[start[ii,None]+(ee[:,None]+offs).clamp_min(0)]
    z=x-x.mean(1,keepdim=True)
    def pool(z,n):return F.normalize(F.adaptive_avg_pool1d(z[:,None],n)[:,0] if z.size(1)>n else z)
    return F.normalize(torch.cat([pool(z,min(L,96)),pool(z[:,-min(L,32):],32)*.6,pool(z.cumsum(1)-z.cumsum(1).mean(1,keepdim=True),24)*.38],1))
 D=key(src[:5],e[:5]).size(1);db=torch.empty((M,D),device=dev,dtype=torch.float16)
 for i in range(0,M,32768):db[i:i+32768]=key(src[i:i+32768],e[i:i+32768]).half()
 q=key(torch.arange(N,device=dev),n).half()
 gen=torch.Generator(device=dev).manual_seed(715);C=max(16,min(1024,int(.46*M**.5)));sample=db[torch.randint(M,(min(65536,M),),device=dev,generator=gen)];cent=sample[:C].clone()
 for _ in range(10):
    lab=torch.cat([(v@cent.T).argmax(1) for v in sample.split(8192)])
    av=torch.zeros(C,D,device=dev).index_add_(0,lab,sample.float());cent=torch.where(av.abs().sum(1,keepdim=True)>0,F.normalize(av),cent.float()).half()
 lab=torch.cat([(v@cent.T).argmax(1) for v in db.split(8192)]);perm=lab.argsort();counts=lab.bincount(minlength=C).cpu().numpy();loc=np.r_[0,counts.cumsum()]
 db=db[perm];sim=q@cent.T
 # Query both signs. Targets and potential predictors can have opposite loadings.
 cs=torch.cat([sim.topk(min(5,C),1).indices,(-sim).topk(min(3,C),1).indices],1).cpu().numpy()
 K=72;vals=torch.full((N,K),-9.,dtype=torch.float16,device=dev);idx=torch.zeros(N,K,dtype=torch.long,device=dev)
 for c in range(C):
    l=counts[c];rows=np.where((cs==c).any(1))[0]
    if not l or not len(rows):continue
    mat=db[loc[c]:loc[c+1]]
    for ar in np.array_split(rows,1+len(rows)*l//4000000):
        if not len(ar):continue
        ii=torch.as_tensor(ar,device=dev);v,i=(q[ii]@mat.T).abs().topk(min(K,l),dim=1)
        sc,ix=torch.cat([vals[ii],v],1).topk(K,1);idx[ii]=torch.cat([idx[ii],perm[i+loc[c]]],1).gather(1,ix);vals[ii]=sc
 return src[idx],e[idx]
@torch.no_grad()
def infer(d,off,g,report=False):
 dev='cuda' if torch.cuda.is_available() else 'cpu';t0=time.time();n=d['lens']-off
 y=np.concatenate(split(d,off));dd={**d,'y':y,'lens':n};dt=Data(dd,dev);h,s=dt.h,dt.s;inv=torch.as_tensor(innovations(y,n,s),device=dev)
 sizes={'YEARLY':([9,18],80,64),'QUARTERLY':([20,48],160,128),'MONTHLY':([24,60],144,216),'DAILY':([48,144],560,640),'WEEKLY':([32,96],350,384),'HOURLY':([48,168],384,480)}
 ls,cap,T=sizes[g];kk=[];tt=[]
 for L in ls:
    ki,ti=bins(dt,inv,L,cap,dev);kk.append(ki);tt.append(ti)
 K=torch.cat(kk,1);E=torch.cat(tt,1);n=dt.n;st=dt.start;y=dt.y;N=dt.N;rg=torch.arange(-T,0,device=dev);ff=torch.arange(h,device=dev)
 result=[];confs=[]
 def process(x,xlog):
    # Forecast normal change from cyclical component, smoothed level and drift.
    z=xlog;last=z[:,:,-1:];H=min(h,T//2)
    sl=(z[:,:,-H:].mean(2,keepdim=True)-z[:,:,-min(T,4*H):-2*H].mean(2,keepdim=True))/(2.5*H)
    drift=sl*(ff+1)*.45
    sea=last*0
    if s>1:
        cyc=min(6,T//s);v=z[:,:,-cyc*s:].reshape(z.size(0),z.size(1),cyc,s);pat=(v-v.mean(3,keepdim=True)).mean(2)
        sea=pat.repeat(1,1,(h+s-1)//s)[:,:,:h]-pat[:,:,-1:]
    return drift+.8*sea
 for ii in torch.arange(N,device=dev).split(max(16,min(128,2200000//(T*K.shape[1])))):
    kk=K[ii];e=E[ii];B,M=kk.shape
    iq=st[ii,None]+(n[ii,None]+rg).clamp_min(0)
    ix=st[kk][:,:,None]+(e[:,:,None]+rg).clamp_min(0);zq=inv[iq][:,None];zx=inv[ix]
    ov=torch.minimum(n[ii,None],e)
    mask=(ov[:,:,None]+rg>0).float()
    def corr(a,b,w):
        w=w/w.sum(2,keepdim=True).clamp_min(1);a=a-(a*w).sum(2,keepdim=True);b=b-(b*w).sum(2,keepdim=True)
        ab=(a*b*w).sum(2);v=(a.square()*w).sum(2)*(b.square()*w).sum(2)
        return ab/(v+.000001).sqrt()
    c=corr(zq,zx,mask)
    recent=(rg[None,None]>=-(ov.clamp(max=T)[:,:,None]//2));c1=corr(zq,zx,mask*recent);c2=corr(zq,zx,mask*~recent)
    sg=torch.sign(c);r=(.4*c.abs()+.3*torch.minimum(c1*sg,c2*sg)+.15*(c1+c2)*sg).clamp(0,1)
    # significance above chance over a large searched pool of historical innovations
    nobs=ov.clamp(1,T);th=(4.2/nobs.float().sqrt()).clamp(.10,.90);score=((r-th)/(1-th)).clamp(-1.,1)
    score=score-1.8*((kk==ii[:,None])&(n[ii,None]-e<max(4,h))).float()
    # allow each distinct source only one alignment
    perm=score.argsort(1,descending=True);ids=kk.gather(1,perm)
    dup=(ids[:,:,None]==ids[:,None,:]).tril(-1).any(2)
    sel=(score.gather(1,perm)-1.9*dup).topk(20,1).indices
    it=perm.gather(1,sel);k=kk.gather(1,it);e=e.gather(1,it);r=r.gather(1,it);score=score.gather(1,it);sign=sg.gather(1,it)
    ix=st[k][:,:,None]+(e[:,:,None]+rg).clamp_min(0)
    xx=y[ix];qq=y[iq][:,None];x=xx.clamp_min(.001).log();q=qq.clamp_min(.001).log()
    dx=x.diff();dq=q.diff();nobs=torch.minimum(n[ii,None],e).clamp(max=T);mx=((rg[1:]+nobs[:,:,None])>1).float()
    # clipped covariance loadings matched across compatible historical returns.
    w=mx*(.55+.45*.5**(-rg[1:]/max(10,T//3)));w=w/w.sum(2,keepdim=True).clamp_min(1)
    sigx=(dx.abs()*w).sum(2,keepdim=True)+.0002;sigq=(dq.abs()*w).sum(2,keepdim=True)+.0002
    ux=(dx/sigx).clamp(-5,5);uq=(dq/sigq).clamp(-5,5)
    ux-=(ux*w).sum(2,keepdim=True);uq=uq-(uq*w).sum(2,keepdim=True)
    b=(ux*uq*w).sum(2,keepdim=True)/((ux.square()*w).sum(2,keepdim=True)+.015)*sigq/sigx
    js=ff[None,None];fidx=(e[:,:,None]+js).minimum(n[k][:,:,None]-1);xf=y[st[k][:,:,None]+fidx].clamp_min(.001).log()
    avail=(n[k]-e);yf=(xf-x[:,:,-1:])-process(xx,x).gather(2,ff[None,None].expand_as(xf).minimum(avail[:,:,None]-1))
    shock=(b*yf)
    # conditional levels vs a common-shock correction, including partial future records.
    # Use credible alignment for a decaying number of further steps after last known donor change.
    extra=(js+1-avail[:,:,None]).clamp_min(0)
    atten=.5**(extra/max(h*.8,2))
    age=.5**(extra/max(h*.5,2))
    conc=(18 if g in ('YEARLY','QUARTERLY') else 11.)
    wr=((score-score[:,:1])*conc).clamp(-20,0).exp()[:,:,None]*age
    wr/=wr.sum(1,keepdim=True).clamp_min(.00001)
    v=shock*atten;sig=sigq[:,:1].squeeze(1)*((ff+1).sqrt()+.5)
    v=v.clamp(-sig[:,None,:]*9,sig[:,None,:]*9)
    mu=(v*wr).sum(1)
    for _ in range(2):
        wt=wr/(.5+(v-mu[:,None]).abs()/sig[:,None,:]);mu=(wt*v).sum(1)/wt.sum(1).clamp_min(1e-8)
    dis=((mu[:,None]-v).abs()*wr).sum(1)/sig
    r1=(age*(score[:,:,None]+1)).amax(1)-1
    r0=score[:,0:1].expand_as(mu);mid=(score[:,:,None]*wr).sum(1);ne=1/wr.square().sum(1).clamp_min(1e-6)
    result.append(torch.stack([mu,(v*wr).sum(1),v[:,0]],1).cpu().numpy())
    confs.append(torch.stack([r0,r1,mid,dis,ne,(age*wr).sum(1),r[:,0:1].expand_as(mu)],1).cpu().numpy())
 if report:print(g,'signal time',round(time.time()-t0),flush=True)
 return np.concatenate(result),np.concatenate(confs)
def apply_signal(p,sh,cf,g):
 # gate by significance and level of agreement among retrieved, distinct donors
 r0=cf[:,0];a=np.clip((r0-.055)/.48,0,1)*cf[:,5]/(1+.14*cf[:,3])
 if g=='YEARLY':a=np.clip((r0-.3)/.5,0,1)*cf[:,5]/(1+.24*cf[:,3])
 return p*np.exp(np.clip(a*sh[:,0],-.9,.9))
if __name__=='__main__':
 import sys
 from evalmodels import evaluate,get
 torch.set_num_threads(1)
 for g in sys.argv[1:] or ['DAILY','QUARTERLY','MONTHLY','YEARLY','WEEKLY','HOURLY']:
    d=cached(g);sh,cf=infer(d,d['h'],g,True);np.savez('/tmp/research/'+g+'_signal.npz',sh=sh,cf=cf)
    base=np.load('/tmp/research/basepred_'+g+'.npy');new=apply_signal(base,sh,cf,g);p2=np.load('/tmp/research/blendpred_'+g+'.npy')
    print(g,'base',evaluate(get(g)[0],base,get(g)[1]),'signal',evaluate(get(g)[0],new,get(g)[1]),'refined',evaluate(get(g)[0],apply_signal(p2,sh,cf,g),get(g)[1]),'cred',np.quantile(cf[:,0],[.01,.1,.5,.9]),flush=True)
