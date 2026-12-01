import os,sys,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import *
from neural import Data,configure,logloss,infer,collect_validation

def lin_interp(x, pos):
    n=x.shape[-1]
    p=(pos*(n-1)).clamp(0,n-1)
    idx=p.long()
    v=x.gather(1,idx)
    u=x.gather(1,(idx+1).clamp(max=n-1))
    return v+(u-v)*(p-idx)

class HitsBlock(nn.Module):
    def __init__(self,pool,knots,width,drop):
        super().__init__()
        self.pool=pool
        self.length=256//pool
        self.knots=knots
        self.net=nn.Sequential(nn.Linear(2*self.length+104,width),nn.LayerNorm(width),nn.GELU(),
             nn.Dropout(drop),nn.Linear(width,width),nn.GELU(),nn.Dropout(drop),nn.Linear(width,width),nn.GELU())
        self.fore=nn.Linear(width,knots)
        self.s=nn.Linear(width,24)
        self.back=nn.Linear(width,max(self.length,16))
        nn.init.normal_(self.fore.weight, std=.003)
        nn.init.normal_(self.s.weight, std=.002)
        nn.init.zeros_(self.fore.bias)
        nn.init.zeros_(self.s.bias)

    def forward(self,x,xx,v,fe,tp,phaseids,m):
        vm=v.reshape(-1,self.length,self.pool)
        r0=x.reshape(-1,self.length,self.pool)
        r1=xx.reshape(-1,self.length,self.pool)
        xp=torch.cat((r0.sum(-1)/(vm.sum(-1).clamp_min(1)),r1.mean(-1),fe),1)
        r=self.net(xp)
        b=self.back(r)
        b=F.interpolate(b[:,None],size=256,mode='linear',align_corners=False).squeeze(1)*v
        fore=lin_interp(self.fore(r),tp)
        s=self.s(r)
        z=(torch.arange(24,device=s.device)[None,:]<m)*s
        s=(s-z.sum(1,keepdim=True)/m).gather(1,phaseids)
        return b,fore,s

class NHits(nn.Module):
    def __init__(self,width=224,drop=.15,kind=0,lookback=6):
        super().__init__()
        self.kind=kind;self.lookback=lookback
        self.fe=nn.Embedding(8,12)
        self.ca=nn.Embedding(8,10)
        self.state=nn.Sequential(nn.Linear(89+1+1+1+1+22+24+9, 144),nn.LayerNorm(144),nn.GELU(),
                            nn.Dropout(drop),nn.Linear(144,104),nn.GELU())
        self.bl=nn.ModuleList([HitsBlock(p,k,width,drop) for p,k in ((8,4),(4,8),(2,16),(1,30))])
        self.base=nn.Linear(104,4)
        nn.init.zeros_(self.base.bias)
        nn.init.normal_(self.base.weight,std=.003)
        self.register_buffer('future',torch.arange(48)[None,:])
        self.register_buffer('past',torch.arange(-256,0)[None,:])
    def forward(self,x,lv,valid,phase,mov,ref,tg,rd,f,c,h):
        m=torch.where(f==2,12,torch.where(f==1,4,torch.where(f==4,7,torch.where(f==5,24,1))))[:,None]
        fcidx=(self.future%m).expand(len(x),-1)
        bcidx=(self.past%m).expand(len(x),-1)
        ok=(self.past>=-torch.clamp(h[:,None]*self.lookback+2*m,min=25,max=256)) & valid
        base_phase=phase.gather(1,bcidx)
        l=(lv-base_phase)*valid
        dev=((l[:,-1:]-l[:,-min(32,256):]).abs()*valid[:,-32:]).mean(1)
        sc=(.0035+.25*rd.clamp(max=.75)+.28*dev+.24*x[:,342].clamp(max=.8)).clamp(.004,.85)
        orig=(l-l[:,-1:])/sc[:,None]
        orig=orig.clamp(-8,8)*ok
        trendbase=.7*l[:,-1]+.3*mov
        s1=x[:,546:570]
        feats=torch.cat([x[:,320:409].clamp(-5,5),sc[:,None],rd[:,None].log().clamp(-9,3)*.18,
             ref[:,None]*.15,h[:,None]/48,self.fe(f),self.ca(c),(s1/sc[:,None]).clamp(-7,7),
             orig[:,-33::4]],1)
        fe=self.state(feats)
        p=(self.future+1)/h[:,None].float()
        t=p.clamp(max=1.)
        a=self.base(fe)
        vel=x[:,352].clamp(-.2,.2)
        base=(torch.lerp(trendbase,l[:,-1],a[:,0].sigmoid().float())[:,None]
             +(1.+a[:,1:2].tanh())*.76*phase
             +a[:,2:3].tanh()*2.1*vel[:,None]*t)
        g=orig
        pr=torch.zeros_like(base)
        for i,b in enumerate(self.bl):
            k,z,s=b(g,orig,ok,fe,t,fcidx,m)
            g=g-k*(.80 if self.kind==0 else .49)
            pr=pr+z*(.66 if i==0 else .49)+s*(.42 if i>0 else .22)
        return base+sc[:,None]*pr

def aug_pack(pack0,tail,seed,how=1.):
    y,n,h,m,f,c=pack0
    if how<=0:return pack0,np.zeros(len(y),bool)
    ww=y.shape[1]
    rng=np.random.RandomState(seed)
    N0=len(y)
    count=int(N0*how)
    targets=[]
    conv={(2,1):3,(2,0):12,(1,0):4}
    poss=[(1,0,.38),(2,0,.51),(2,1,.55)]
    for a,b,p in poss:
        step=conv[(a,b)]
        V=np.flatnonzero((f==a)&(n-tail*h>=(10 if b==0 else 19)*step))
        if len(V):targets.append(np.stack((V,np.full_like(V,b)),1))
    if not targets:return pack0,np.zeros(N0,bool)
    tot=np.concatenate(targets,0)
    j=rng.choice(len(tot),size=count,replace=len(tot)<count)
    md=tot[j]
    yh=np.zeros((len(j),ww),np.float32)
    nn0=np.empty(len(j),np.int32)
    for i,(orig,tf) in enumerate(md):
        step=conv[(int(f[orig]),int(tf))]
        end=ww-tail*h[orig]-rng.randint(step)
        start=max(0,ww-n[orig])
        nn=(end-start)//step
        vv=y[orig,end-nn*step:end].reshape(nn,step)
        if rng.rand()<.58:
            s=vv.mean(1)
        else:
            s=vv[:,-1]
        yh[i,-nn:]=s
        nn0[i]=nn
    f0=md[:,1].astype(np.int32)
    hh0=np.where(f0==0,6,8).astype(np.int32)
    mm0=np.where(f0==0,1,4).astype(np.int32)
    x=(yh,nn0,hh0,mm0,f0,c[md[:,0]])
    return tuple(np.concatenate((a,b),0) for a,b in zip(pack0,x)),np.arange(N0+len(j))>=N0

def load_model(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    m=NHits(**ck['config']).to(device)
    m.load_state_dict(ck['weights'])
    m.eval()
    return m

def train():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--tag',default='h1')
    ap.add_argument('--mode',default='val',choices=('val','v2','final'))
    ap.add_argument('--steps',type=int,default=5000)
    ap.add_argument('--schedule',type=int,default=0)
    ap.add_argument('--batch',type=int,default=1024)
    ap.add_argument('--width',type=int,default=208)
    ap.add_argument('--seed',type=int,default=994)
    ap.add_argument('--alpha',type=float,default=.078)
    ap.add_argument('--drop',type=float,default=.15)
    ap.add_argument('--augment',type=float,default=0.)
    ap.add_argument('--aug',type=float,default=.45)
    ap.add_argument('--near',type=float,default=.03)
    ap.add_argument('--kind',type=int,default=0)
    ap.add_argument('--lookback',type=int,default=6)
    ap.add_argument('--square',type=float,default=.08)
    ap.add_argument('--cluster_bias',type=float,default=0.)
    a=ap.parse_args()
    configure()
    torch.manual_seed(a.seed)
    pp=pack(read_records('/task'),width=640)
    cut={'val':1,'v2':2,'final':0}[a.mode]
    p2,synthetic=aug_pack(pp,cut,a.seed,a.augment)
    d=Data(p2)
    y,n,h,m,f,c=pp
    synth=torch.as_tensor(synthetic,device='cuda')
    margin=(~synth).long()*d.h*cut
    mini=torch.maximum(torch.minimum(d.n//2,(d.m*2).clamp_min(9)),torch.where(d.f<=2,4,16))
    max_sp=d.n-mini-d.h-margin
    train=torch.where(max_sp>=0)[0]
    freq_weight=torch.bincount(d.f[~synth])[d.f[train]].float().pow(-.22)
    freq_weight=freq_weight*torch.where(synth[train],.39,1.)*torch.where(d.f[train]<=1,1.+a.cluster_bias,1.)
    freq_weight/=freq_weight.sum()
    max_sp=max_sp.clamp(0,d.w-260)
    if cut:
        vi=np.load(f'/work/stats{cut}.npz')['idx']
        val=torch.as_tensor(vi,device='cuda')
        gt,dd=collect_validation(pp,cut)
    cfg=dict(width=a.width,drop=a.drop,kind=a.kind,lookback=a.lookback)
    model=NHits(**cfg).cuda()
    md=NHits(**cfg).cuda()
    ema={k:v.detach().clone() for k,v in model.named_parameters()}
    opt=torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.025,fused=True)
    t0=time.time()
    print(a,len(train),flush=True)
    best=1e9
    for it in range(1,a.steps+1):
        if (it-1)%50==0:
            draws=torch.multinomial(freq_weight,a.batch*50,replacement=True).reshape(50,a.batch)
        ids=train[draws[(it-1)%50]]
        r=torch.rand(a.batch,device='cuda')
        q=torch.rand(a.batch,device='cuda')
        rt=torch.where(q<.12+a.near,torch.zeros_like(r),torch.where(q<.81,r.pow(2.55),r))
        cts=margin[ids]+d.h[ids]+(rt*(max_sp[ids]+1)).long()
        x=d.batch(ids,cts,True,aug=a.aug)
        model.train()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.0011*min(1.,it/150)*(.16+.84*(1+math.cos(math.pi*it/(a.schedule or a.steps)))*.5)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ls=logloss(model,x,.013,a.alpha,a.square,adaptive=True)
        ls.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.55)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(ema.values()),list(model.parameters()),.022)
        if it%500==0 or it==a.steps:
            md.load_state_dict({**model.state_dict(),**ema})
            if cut:
                pred=infer(md,d,cut,ids=val)
                s=np.nanmean(masked_stats(pred,gt[vi],h[vi],dd[vi]),axis=0)
                score=s[0]+7.8*s[1]
                print(it,float(ls),s,score,time.time()-t0,flush=True)
            else:
                score=-it
                print(it,float(ls),time.time()-t0,flush=True)
            if score<best:
                best=score
                pp='/work/'+a.tag
                torch.save({'weights':{k:v.cpu() for k,v in md.state_dict().items()},'config':cfg},pp+'.pt.tmp')
                os.replace(pp+'.pt.tmp',pp+'.pt')
                if cut:np.save(pp+'_pred.npy',pred)

if __name__=='__main__':train()
