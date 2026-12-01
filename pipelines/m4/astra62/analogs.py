"""Partial-horizon, variable length related-series regression using only historical precedents."""
import os,numpy as np,torch,math,time
from torch.nn import functional as F
from neural import Data
from data import cached
G={'YEARLY':(10,22,44),'MONTHLY':(24,54,114),'QUARTERLY':(14,32,76),'HOURLY':(48,144,336),'DAILY':(24,64,160),'WEEKLY':(24,64,160)}
@torch.no_grad()
def candidates(d,off,g,L,dev,query_count=None,bank_start=0,neighbors=64,both_signs=False):
    y=d.y;start=d.start;n=d.n-off;N=query_count or d.N;s=d.s;h=d.h;rg=torch.arange(-L,0,device=dev)
    mp=max(5,min(L,12));cnt=(n-mp).clamp_min(0);cnt[:bank_start]=0
    # full resolution for smaller groups, local reranking at adjacent timestamps
    stride=2 if cnt.sum()>4500000 else 1
    cnt=(cnt+stride-1)//stride
    src=torch.arange(d.N,device=dev).repeat_interleave(cnt)
    tt=n[src]-1-(torch.arange(len(src),device=dev)-(cnt.cumsum(0)-cnt)[src])*stride;M=len(tt)
    def key(i,e):
        x=y[start[i,None]+(e[:,None]+rg).clamp_min(0)]
        a=x-x.mean(1,keepdim=True)
        t=torch.linspace(-1.,1.,L,device=dev)[None]
        slope=(a*t).sum(1,keepdim=True)/t.square().sum();b=a-t*slope
        D=torch.diff(a)
        def vec(z,n):
            z=F.adaptive_avg_pool1d(z[:,None],n)[:,0] if z.shape[1]>n else z
            return F.normalize(z,dim=1,eps=.0001)
        return F.normalize(torch.cat([vec(a,32)*.7,vec(b,40)*.85,vec(D,52)*.85,vec(D[:,-min(12,L-1):],12)*.45],1))
    dim=key(src[:5],tt[:5]).size(1);db=torch.empty((M,dim),dtype=torch.float16,device=dev)
    for i in range(0,M,32768):db[i:i+32768]=key(src[i:i+32768],tt[i:i+32768]).half()
    q=key(torch.arange(N,device=dev),n[:N]).half()
    gen=torch.Generator(device=dev).manual_seed(3222);C=max(16,min(896,int(.42*M**.5)));sample=db[torch.randint(M,(min(72000,M),),device=dev,generator=gen)];cent=sample[:C].clone()
    for _ in range(9):
        lab=torch.cat([(z@cent.T).argmax(1) for z in sample.split(8192)])
        avg=torch.zeros(C,dim,device=dev).index_add_(0,lab,sample.float())
        cent=torch.where(avg.abs().sum(1,keepdim=True)>0,F.normalize(avg),cent.float()).half()
    lab=torch.cat([(z@cent.T).argmax(1) for z in db.split(8192)]);perm=lab.argsort();loc=np.r_[0,lab.bincount(minlength=C).cpu().numpy().cumsum()]
    db=db[perm];cl0=q@cent.T;cl=cl0.topk(min(C,6),dim=1).indices
    if both_signs:cl=torch.cat([cl,(-cl0).topk(min(C,4),dim=1).indices],1)
    cl=cl.cpu().numpy()
    K=neighbors;vals=torch.full((N,K),-200.,device=dev,dtype=torch.float16);args=torch.zeros((N,K),device=dev,dtype=torch.long)
    for c in range(C):
        l=loc[c+1]-loc[c];rows=np.where((cl==c).any(1))[0]
        if not l or not len(rows):continue
        X=db[loc[c]:loc[c+1]]
        for ar in np.array_split(rows,1+int(len(rows)*l//5000000)):
            if not len(ar):continue
            i=torch.as_tensor(ar,device=dev);sim=q[i]@X.T
            if both_signs:sim=sim.abs()
            v,j=sim.topk(min(K,l),1)
            bv,bj=torch.cat([vals[i],v],1).topk(K,1);args[i]=torch.cat([args[i],perm[j+loc[c]]],1).gather(1,bj);vals[i]=bv
    ids=src[args];e=tt[args]
    if stride>1: # adjacent timestamps recover exact fine alignment
        ids=ids.repeat(1,3);e=torch.cat([e,(e-1).clamp_min(1),(e+1).minimum(n[ids[:,:K]]-1)],1)
    return ids,e
@torch.no_grad()
def match(d,off,g,report=False,query_count=None,bank_start=0,lengths=None,neighbors=64,both_signs=False):
    dev='cuda' if torch.cuda.is_available() else 'cpu';dt=Data(d,dev)
    t0=time.time();Ls=G[g] if lengths is None else lengths
    cs=[];ts=[]
    for L in Ls:
        i,t=candidates(dt,off,g,L,dev,query_count,bank_start,neighbors,both_signs);cs.append(i);ts.append(t)
    ids=torch.cat(cs,1);times=torch.cat(ts,1);n=dt.n-off;start=dt.start;y=dt.y;N=query_count or dt.N;h=dt.h
    res=[];conf=[];detail=[]
    L=max(Ls)*2;rg=torch.arange(-L,0,device=dev)
    batch=max(12,min(96,1600000//(L*ids.shape[1])))
    for ii in torch.arange(N,device=dev).split(batch):
        B=len(ii);kk=ids[ii];ee=times[ii]
        # Pairwise alignment permits trend in the affine relation. Long/short scale errors guard against chance matches.
        both=(torch.minimum(n[ii,None],ee)[:,:,None]+rg>0)
        x=y[start[kk][:,:,None]+(ee[:,:,None]+rg).clamp_min(0)]
        q=y[start[ii,None]+(n[ii,None]+rg).clamp_min(0)][:,None]
        fmask=((n[kk]-ee)[:,:,None]>torch.arange(h,device=dev)[None,None,:])
        fut=y[start[kk][:,:,None]+(ee[:,:,None]+torch.arange(h,device=dev)[None,None,:]).minimum(n[kk][:,:,None]-1)]
        # Recency-weighted robust OLS: locally affine, or linear trend plus a source trajectory
        wt=both.float()*(.25+.75*.5**(-rg/max(L/3.,8.)))[None,None]
        wt=wt/wt.sum(2,keepdim=True).clamp_min(.001)
        def avg(a):return (wt*a).sum(2,keepdim=True)
        mx=avg(x);mq=avg(q);mt=avg(rg);t=(rg-mt);vx=x-mx;vq=q-mq
        vtt=avg(t*t)+.01
        sx=avg(vx*t)/vtt;sq=avg(vq*t)/vtt
        xd=vx-sx*t;qd=vq-sq*t
        vs=avg(vx*vx);b0=avg(vx*vq)/(vs+1e-8)
        b1=avg(xd*qd)/(avg(xd*xd)+vs*.0001+1e-8)
        b1=.95*b1+.05*b0
        slope=(sq-sx*b1)
        b=.82*b1+.18*b0
        delta=.82*slope
        fit=mq+b*(x-mx)+delta*t
        err=q-fit
        difq=torch.diff(q);difx=torch.diff(x);dife=torch.diff(err);dw=wt[:,:,1:]*both[:,:,:-1];dw=dw/dw.sum(2,keepdim=True).clamp_min(.001)
        # Calibration against historical one-step changes and detrended amplitude
        sv=(q[:,:,-1:].abs()*.0004+1e-5)
        vol=(dw*difq.abs()).sum(2,keepdim=True)+sv
        lev=(avg(qd.abs())+.45*vol)
        er=avg(err.abs());der=(dw*dife.abs()).sum(2,keepdim=True)
        recent=err[:,:,-min(10,L):].abs().mean(2,keepdim=True)
        D=(.43*er/lev+.36*der/vol+.21*recent/(vol+.3*lev))
        # penalize coincident small overlaps and near-constant donors 
        overlap=both.sum(2,keepdim=True)
        D=D*(1+.35*(max(14,h*2)/overlap.clamp_min(1)).square().clamp(max=5))+ .04*(8./overlap.clamp_min(1))**2
        bad=(ee<max(5,min(12,h))) | ((kk==ii[:,None]) & ((n[ii,None]-ee)<max(3,h//3)))
        # Few unique past changes are not strong evidence of an analogue.
        mass=(both[:,:,:-1]*difq.abs()).sum(2).square()/((both[:,:,:-1]*difq.square()).sum(2)+1e-9)
        mass2=(both[:,:,:-1]*difx.abs()).sum(2).square()/((both[:,:,:-1]*difx.square()).sum(2)+1e-9)
        eff=torch.minimum(mass,mass2)
        D=D[:,:,0]+bad.float()*8+.48*(1-eff/5.).clamp(0,1)
        D+=.07*(1-avg(qd.abs())[:,:,0]/(vol[:,:,0]+1e-8)).clamp(0,1)
        # Future changes corrected to query's endpoint, use robust partial drift continuation
        j=torch.arange(1,h+1,device=dev)[None,None,:]
        jtrend=j*.97**(.5*j)
        pr=(q[:,:,-1:]+b*(fut-x[:,:,-1:])+delta*jtrend) - .28*(err[:,:,-1:]-avg(err))
        # avoid giving duplicate retrieved points multiple votes
        order=(kk*(int(n.max())+1)+ee).argsort(1);key=(kk*(int(n.max())+1)+ee).gather(1,order)
        dup=F.pad(key[:,1:]==key[:,:-1],(1,0),value=False);inv=order.argsort(1)
        D=D+dup.gather(1,inv).float()*9
        # Confidence/forecast per horizon. Some peers end midway through the requested horizon.
        dist=D[:,:,None]+(~fmask).float()*10
        dd,ix=dist.topk(12,1,largest=False);pv=pr.gather(1,ix)
        ww=((.001+dd[:,:1])/(.001+dd))**5
        ww/=ww.sum(1,keepdim=True)
        orderp=pv.argsort(1);cp=ww.gather(1,orderp).cumsum(1);med=pv.gather(1,orderp).gather(1,(cp<.5).sum(1,keepdim=True).clamp(max=11)).squeeze(1)
        p=.82*med+.18*(pv*ww).sum(1)
        mad=(ww*(pv-p[:,None]).abs()).sum(1)
        vv=(q[:,0,-min(2*h+1,L):].diff().abs().mean(1)+sv[:,0,0]).clamp_min(.0001)
        span=2.5*q.std(2,unbiased=False).clamp_min(.00001)+vv[:,None]*(2+2*j[0].sqrt())
        p=q[:,0,-1:]+(p-q[:,0,-1:]).clamp(-span,span)
        res.append(p.cpu().numpy());conf.append(dd[:,0].cpu().numpy())
        detail.append(torch.stack([dd[:,1],dd[:,5],(mad/vv[:,None]).clamp(max=20),ww[:,0],kk.gather(1,ix[:,0])==ii[:,None]],1).cpu().numpy())
    if report:print(g,'match took',round(time.time()-t0,1),flush=True)
    return np.concatenate(res),np.concatenate(conf),np.concatenate(detail)
def overlay(base,pr,cf,det,g):
    if g=='YEARLY':thr=.12
    elif g=='HOURLY':thr=.16
    elif g=='QUARTERLY':thr=.33
    elif g=='MONTHLY':thr=.24
    elif g=='DAILY':thr=.67
    else:thr=.43
    w=np.clip(1-(cf/thr)**2,0,1)*1/(1+.08*det[:,2]**1.7)
    return base+w*(pr-base)
if __name__=='__main__':
 import sys
 from evalmodels import get,evaluate
 torch.set_num_threads(1)
 for g in sys.argv[1:] or list(G):
    d=cached(g);p,c,t=match(d,d['h'],g,True);np.savez('/tmp/research/'+g+'_analog.npz',pr=p,cf=c,det=t)
    Y,sc=get(g);base=np.load('/tmp/research/basepred_'+g+'.npy');out=overlay(base,p,c,t,g)
    print(g,'base',evaluate(Y,base,sc),'new',evaluate(Y,out,sc),'cf',np.quantile(c,[.01,.1,.5,.9]),flush=True)
