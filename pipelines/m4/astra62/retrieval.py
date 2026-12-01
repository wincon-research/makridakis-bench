"""Within-packet window analogues: index historical windows, with affine-invariant shape/difference keys."""
import numpy as np,torch,os,math,time
from torch.nn import functional as F
from neural import Data
from data import cached
Ls={'YEARLY':[8,16,28],'QUARTERLY':[12,28,52],'MONTHLY':[24,48,96],'HOURLY':[48,168,336],'DAILY':[16,40,80],'WEEKLY':[20,52,104]}
def moments(x):return x.mean(-1,keepdim=True),x.std(-1,unbiased=False,keepdim=True).clamp_min(.00001)
@torch.no_grad()
def knn(d,L,off=0,seed=734,report=False):
    t=time.time();dev='cuda' if torch.cuda.is_available() else 'cpu'
    data=Data(d,dev);y,h,s=data.y,data.h,data.s
    N=data.N;start=data.start;n=data.n-off;cat=data.cat
    # bank of indices array, all available completions within each history
    mp=max(4,min(L, (s if s>1 else 5)))
    count=(n-h-mp+1).clamp_min(0)
    # cap dense daily bank; retain recent windows, thin far history
    stride=2 if count.sum().item()>4000000 else 1
    count=torch.div(count+stride-1,stride,rounding_mode='floor')
    src=torch.arange(N,device=dev).repeat_interleave(count)
    ti=(torch.arange(len(src),device=dev)-(count.cumsum(0)-count)[src])*stride
    times=n[src]-h-ti
    offs=torch.arange(-L,0,device=dev)
    def windows(src,times):return y[start[src,None]+(times[:,None]+offs).clamp_min(0)]
    def pool(z,dim):
        if z.shape[1]<=dim:return z
        return F.adaptive_avg_pool1d(z[:,None],dim).squeeze(1)
    rp=None
    def keys(src,times):
        x=windows(src,times);mu,std=moments(x);z=(x-mu)/std
        dz=x[:,1:]-x[:,:-1];m,sd=moments(dz);dn=(dz-m)/sd
        a=pool(z,48);b=pool(dn,32);c=pool(z[:,-max(4,L//3):],20)
        # centered slopes and recent levels, no target-side features
        a=F.normalize(a,dim=1);b=F.normalize(b,dim=1)*.65;c=F.normalize(c,dim=1)*.30
        key=torch.cat([a,b,c],1)
        return F.normalize(key,dim=1)
    M=len(src);C=min(768,max(24,int((M**.5)*.34)))
    key0=keys(src[:10],times[:10]);D=key0.shape[-1]
    db=torch.empty((M,D),device=dev,dtype=torch.float16)
    for i in range(0,M,32768):
        sl=slice(i,i+32768);db[sl]=keys(src[sl],times[sl]).half()
    q=keys(torch.arange(N,device=dev),n).half()
    # Spherical IVF. Final distances recomputed in float32 on reranked matches.
    gen=torch.Generator(device=dev).manual_seed(seed)
    sample=db[torch.randint(M,(min(64000,M),),device=dev,generator=gen)]
    cent=sample[torch.randperm(len(sample),device=dev,generator=gen)[:C]].clone()
    for _ in range(9):
        lab=torch.cat([(z@cent.T).argmax(1) for z in sample.split(8192)])
        means=torch.zeros(C,D,device=dev).index_add_(0,lab,sample.float())
        cent=torch.where(means.abs().sum(1,keepdim=True)>0,F.normalize(means),cent.float()).half()
    lab=torch.cat([(z@cent.T).argmax(1) for z in db.split(16384)])
    perm=lab.argsort();ls=lab.bincount(minlength=C).cpu().numpy();loc=np.r_[0,np.cumsum(ls)]
    db=db[perm];cs=(q@cent.T).topk(min(6,C),dim=1).indices.cpu().numpy()
    Q=128;best=torch.full((N,Q),-1e4,device=dev,dtype=torch.float);arg=torch.zeros((N,Q),device=dev,dtype=torch.long)
    for c in range(C):
        if not ls[c]:continue
        rows=np.where((cs==c).any(1))[0]
        if not len(rows):continue
        vec=db[loc[c]:loc[c+1]]
        for ar in np.array_split(rows,max(1,int(len(rows)*ls[c]//4000000+1))):
            if len(ar)==0:continue
            ii=torch.as_tensor(ar,device=dev);sim=q[ii]@vec.T
            dis,ids=sim.topk(min(Q,ls[c]),dim=1)
            sc,pos=torch.cat([best[ii],dis.float()],1).topk(Q,1)
            arg[ii]=torch.cat([arg[ii],perm[ids+loc[c]]],1).gather(1,pos);best[ii]=sc
    del db,perm,lab,cs,q
    out=[];conf=[]
    for ii in torch.arange(N,device=dev).split(256):
        ki=arg[ii];kk=src[ki];kt=times[ki]
        xx=windows(kk.flatten(),kt.flatten()).reshape(len(ii),Q,L);qx=windows(ii,n[ii])[:,None]
        mx,sdx=moments(xx);mq,sdq=moments(qx)
        # robust projection to query scale. Exact copies maintain full weight.
        cov=((xx-mx)*(qx-mq)).mean(2,keepdim=True)
        beta=(cov/sdx.square()).clamp_min(0)
        fit=beta*(xx-mx)+mq
        err=qx-fit
        lastw=max(2,min(s if s>1 else h//2,L//3))
        bias=.45*err[:,:,-1:]+.35*err[:,:,-lastw:].mean(2,keepdim=True)+.2*err[:,:,-L//2:].mean(2,keepdim=True)
        # More useful confidence: residual / change and phase prediction errors.
        vol=(qx[:,:,1:]-qx[:,:,:-1]).abs().mean(2)+.001*qx[:,:,-1].abs()+.00001
        volq=vol[:,0]
        errscale=err.abs().mean(2)/vol+1e-6
        trendratio=(sdx[:,:,0]/(mx[:,:,0].abs()+.01))/(sdq[:,:,0]/(mq[:,:,0].abs()+.01)).clamp_min(1e-7)
        prop=trendratio.clamp(.01,100).log().abs()
        dist=((err/vol[:,:,None]).square().mean(2).sqrt()*.6 + (err[:,:,-lastw:].abs().mean(2)/vol)*.4).clamp_min(.000002)
        normgap=(kt-n[ii,None]).abs()/(n[ii,None]+1)
        penalty=1+.16*(cat[kk]!=cat[ii,None]).float()+.13*prop.clamp(max=4)+.14*normgap.clamp(max=2)
        dist*=penalty
        sel=dist.argsort(1);take=sel[:,:40]
        kk=kk.gather(1,take);kt=kt.gather(1,take)
        bb=beta[:,:,0].gather(1,take);ma=mx[:,:,0].gather(1,take);bi=bias[:,:,0].gather(1,take)
        Y=y[(start[kk]+kt)[:,:,None]+torch.arange(h,device=dev)[None,None,:]]
        pr=(Y-ma[:,:,None])*bb[:,:,None]+mq+bi[:,:,None]
        dist=dist.gather(1,take)
        # attenuate multiple temporally adjacent examples from the same series
        overlap=((kk[:,:,None]==kk[:,None,:]) & ((kt[:,:,None]-kt[:,None,:]).abs()<max(h,3)))
        rep=overlap.tril(diagonal=-1).sum(2)+1
        ps=[]
        for power in (2.,6.):
            weights=((dist[:,:1]+.000001)/(dist+.000001))**power / rep.float()
            weights=weights/weights.sum(1,keepdim=True)
            order=pr.argsort(1);cum=weights[:,:,None].expand_as(pr).gather(1,order).cumsum(1)
            med=pr.gather(1,order).gather(1,(cum<.5).sum(1,keepdim=True).clamp(max=39)).squeeze(1)
            ps.append(med*.8+.2*(pr*weights[:,:,None]).sum(1))
        ps.append(pr[:,0]);out.append(torch.stack(ps,1).cpu().numpy())
        conf.append(torch.stack([dist[:,0],dist[:,3],dist[:,15],dist[:,-1],(kk[:,0]==ii).float(),prop.gather(1,take)[:,0],normgap.gather(1,take)[:,0],volq/(qx[:,0,-1].abs()+.001)],1).cpu().numpy())
    if report:print('time',round(time.time()-t,2),'M',M,'C',C,flush=True)
    return np.concatenate(out),np.concatenate(conf)
if __name__=='__main__':
 import sys
 from evalmodels import evaluate,get
 torch.set_num_threads(2)
 for g in sys.argv[1:] or list(Ls):
    d=cached(g);h=d['h']
    for L in Ls[g]:
        pr,cf=knn(d,L,h,report=True);np.savez('/tmp/research/'+g+'_knn'+str(L)+'.npz',pr=pr,cf=cf)
        print(g,L,[evaluate(get(g)[0],p,get(g)[1]).round(4) for p in pr.transpose(1,0,2)],'dist',np.quantile(cf[:,0],[.01,.1,.5,.9]),flush=True)
