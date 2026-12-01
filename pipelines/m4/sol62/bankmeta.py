import os,sys,time,math
import numpy as np
from common import *
from statmod import make,NC
import torch
from torch import nn
from torch.nn import functional as F

class MixNet(nn.Module):
    def __init__(self,width=256,depth=4,drop=.13,kind=0,extra=0):
        super().__init__()
        self.width=width;self.kind=kind;self.extra=extra
        self.pe=nn.Sequential(nn.Linear(NC*9,192),nn.LayerNorm(192),nn.GELU())
        self.a=nn.Linear(217+45+192+24+10+extra,width)
        self.freq=nn.Embedding(8,12)
        self.cat=nn.Embedding(8,12)
        self.rb=nn.ModuleList([nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),nn.Dropout(drop),nn.Linear(width*2,width)) for j in range(depth)])
        self.out=nn.LayerNorm(width)
        self.mix=nn.Linear(width,NC)
        self.tr=nn.Linear(width,4)
        self.sh=nn.Linear(width,1)
        self.res=nn.Linear(width,48)
        self.logit=nn.Linear(width,26)
        self.sp=nn.Linear(width,4)
        for l in [self.mix,self.tr,self.sh,self.res,self.logit,self.sp]:
            nn.init.normal_(l.weight,std=.002);nn.init.zeros_(l.bias)
        self.register_buffer('ffw',torch.tensor([-.6,-.5,.1,-1.,-.5,-.1,-.1,.0,-.5,-.9,-1.,-2.,-.3,-1.6,-1.8,-1.,-.65,-.4,-1.25,-.5,-.45,-.55,1.4]))
        self.register_buffer('future',torch.arange(48).view(1,1,-1))
    def forward(self,X,P,H,Mr,D):
        f=X[:,1].long().clamp(0,7)
        c=X[:,2].long().clamp(0,7)
        pidx=(((H[:,None]-1)*torch.linspace(0,1,9,device=X.device)[None,:]).round().long())
        mid=P[:,22,:1]
        p0=P.gather(2,pidx[:,None,:].expand(-1,NC,-1))
        sc=(.004+.24*D.clamp_max(.8)+.21*X[:,56].abs()+.25*X[:,4].abs()*H.float().sqrt()).clamp(.005,.9)
        Q=(p0-mid[:,None,:])
        pt=self.pe((Q/sc[:,None,None]).reshape(len(X),-1).clamp(-10,10))
        V=X[:,94:139]-X[:,94:95]
        xs=torch.cat([X[:,:217].clamp(-8,8), (V/sc[:,None]).clamp(-12,12),pt,
             self.freq(f),self.cat(c),torch.cat([sc[:,None], p0[:,22],],dim=1),X[:,228:228+self.extra].clamp(-5,5)],dim=1)
        x=self.a(xs)
        for b in self.rb:x=x+.65*b(x)
        x=self.out(x)
        w=(self.mix(x)+self.ffw).softmax(-1).unsqueeze(-1)
        P=(P*w).sum(1)
        t=(self.future[:,0,:]+1)/H[:,None].float()
        ht=t.clamp(max=1.25)
        r=self.tr(x)
        trend=r[:,0:1]+r[:,1:2]*ht+r[:,2:3]*(1-torch.exp(-3*ht))+r[:,3:4]*ht*ht
        m=torch.where(f==4,7,Mr).clamp(1,24)[:,None]
        sf=(self.future[:,0,:]%m).expand(len(x),-1)
        sj=self.logit(x)[:,:24]
        sj=sj-(sj*(self.future[:,0,:24]<m)).sum(1,keepdim=True)/m
        out=P+sc[:,None]*(trend+.70*self.res(x)+.72*sj.gather(1,sf))
        if self.kind==1:
            sig=torch.sigmoid(self.sh(x))
            out=out*(.55+.45*sig)+mid*(.45-.45*sig)
        return out

def obj(p,y,d,h,a,smooth,square):
    p=p.float().clamp(-6,6)
    dd=d[:,None].clamp_min(.0018)
    S=(smooth*(.20+d[:,None].sqrt()*1.7)).clamp(max=smooth*2)
    se=((p-y).square()+S*S).sqrt()-S
    nm=(torch.exp(p)-torch.exp(y.clamp(max=7)))/dd
    Ss=(S/dd).clamp(max=.19)
    me=(nm.square()+Ss.square()).sqrt()-Ss
    aux=F.smooth_l1_loss(p,y,beta=.14,reduction='none')
    o=(2*torch.tanh(se*.5)+a*me+square*aux)
    ww=torch.arange(y.shape[-1],device=y.device)[None,:]<h[:,None]
    o=(o*ww).sum(1)/h
    return o.mean()

class Arrays:
    def __init__(self, num,device='cuda',extra=0):
        self.F=torch.empty((num,228+extra),dtype=torch.float16,device=device)
        self.P=torch.empty((num,NC,48),dtype=torch.float16,device=device)
        self.Y=torch.empty((num,48),dtype=torch.float16,device=device)
        self.H=torch.empty(num,dtype=torch.long,device=device)
        self.M=torch.empty(num,dtype=torch.long,device=device)
        self.D=torch.empty(num,dtype=torch.float32,device=device)
    def fill(self,sl,f,p,y,h,m,d,r):
        f=f.copy()
        f[:,216]=np.log(np.maximum(f[:,216],1))
        f[:,210]*=.35
        f[:,150:160]=f[:,150:160].clip(-3,3)
        self.F[sl]=torch.as_tensor(f)
        self.P[sl]=torch.as_tensor(p)
        self.Y[sl]=torch.as_tensor(y)
        self.H[sl]=torch.as_tensor(h)
        self.M[sl]=torch.as_tensor(m)
        self.D[sl]=torch.as_tensor(d/np.maximum(r,1e-12))
    def __len__(self):return len(self.F)
    def __getitem__(self,i):
        return self.F[i].float(),self.P[i].float(),self.H[i],self.M[i],self.D[i],self.Y[i].float()

@torch.no_grad()
def infer(net,d,bs=1200):
    net.eval()
    dest=[]
    for st in range(0,len(d),bs):
        ff,pp,hh,mm,dd,_=d[st:st+bs]
        p=net(ff,pp,hh,mm,dd).float().clamp(-6,6)
        dest.append(p.cpu().numpy())
    return np.concatenate(dest)

def inference(path,f,p,h,m,d,r,device='cuda',dataset=None,ids=None):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    net=MixNet(**ck['config']).to(device)
    net.load_state_dict(ck['weights'])
    extra=ck['config'].get('extra',0)
    if extra:
        from loocv import cv_features
        ff=[]
        for i in range(0,len(f),24000):
            ix=ids[i:i+24000]
            ff.append(cv_features(dataset,ix,np.zeros(len(ix),np.int32)))
        f=np.concatenate((f,np.concatenate(ff)),1)
    arr=Arrays(len(f),device,extra=extra)
    arr.fill(slice(None),f,p,np.zeros_like(p[:,0]),h,m,d,r)
    return infer(net,arr)

def train():
    import argparse
    from tab import training_samples
    ap=argparse.ArgumentParser()
    ap.add_argument('--tag',default='m1')
    ap.add_argument('--mode',default='val',choices=('val','v2','final'))
    ap.add_argument('--rep',type=int,default=14)
    ap.add_argument('--steps',type=int,default=6400)
    ap.add_argument('--schedule',type=int,default=0)
    ap.add_argument('--batch',type=int,default=1152)
    ap.add_argument('--width',type=int,default=240)
    ap.add_argument('--depth',type=int,default=3)
    ap.add_argument('--drop',type=float,default=.15)
    ap.add_argument('--seed',type=int,default=441)
    ap.add_argument('--alpha',type=float,default=.085)
    ap.add_argument('--smooth',type=float,default=.014)
    ap.add_argument('--square',type=float,default=.12)
    ap.add_argument('--kind',type=int,default=0)
    ap.add_argument('--cv',action='store_true')
    ap.add_argument('--sub',type=float,default=1.)
    ap.add_argument('--augment',type=float,default=0.)
    a=ap.parse_args()
    from neural import configure
    configure()
    torch.manual_seed(a.seed)
    start=time.time()
    cut={'val':1,'v2':2,'final':0}[a.mode]
    d=pack(read_records('/task'))
    y,n,h,m,f,c=d
    if a.augment>0:
        from hits import aug_pack
        d,_=aug_pack(d,cut,a.seed,a.augment)
        n0=len(y)
        y,n,h,m,f,c=d
        a0,b0=training_samples(n[:n0],h[:n0],m[:n0],f[:n0],cut,a.rep,a.seed)
        a1,b1=training_samples(n[n0:],h[n0:],m[n0:],f[n0:],0,max(6,a.rep//2),a.seed+641)
        ids=np.concatenate([a0,n0+a1]);ct=np.concatenate([b0,b1])
    else:
        n0=len(y)
        ids,ct=training_samples(n,h,m,f,cut,a.rep,a.seed)
    if a.sub<1:
        vv=np.random.RandomState(a.seed+13).rand(len(ids))<a.sub
        ids,ct=ids[vv],ct[vv]
    from loocv import cv_features,EXDIM
    E=EXDIM if a.cv else 0
    d0=Arrays(len(ids),extra=E)
    for s in range(0,len(ids),20000):
        sl=slice(s,s+20000)
        i=ids[sl]
        b,z,t,r,dd=make(*d,i,ct[sl])
        if a.cv:b=np.concatenate([b,cv_features(d,i,ct[sl])],1)
        d0.fill(sl,b,z,t,h[i],m[i],dd,r)
    print('dataset',len(d0),time.time()-start,flush=True)
    if cut:
        V=np.load(f'/work/stats{cut}.npz')
        I,Q,T,R,D,H,M,ff=[V[j] for j in ['F','P','Y','R','D','H','S','f']]
        if a.cv:
            vi=V['idx']
            xu=np.concatenate([cv_features(d,ii,h[ii]*cut) for ii in np.array_split(vi,3)])
            I=np.concatenate([I,xu],1)
        val=Arrays(len(T),extra=E)
        val.fill(slice(None),I,Q,T,H,M,D,R)
        target=np.exp(T)*R[:,None]
    cfg=dict(width=a.width,depth=a.depth,drop=a.drop,kind=a.kind,extra=E)
    net=MixNet(**cfg).cuda()
    test=MixNet(**cfg).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.024,fused=True)
    ema={k:v.detach().clone() for k,v in net.named_parameters()}
    best=1.e9
    wt=torch.as_tensor((np.bincount(f[:n0])[f[ids]]**(-.16))*(.8+.2*(ct==(cut+1)*h[ids]))*np.where(ids>=n0,.52,1.),device='cuda',dtype=torch.float32)
    wt/=wt.sum()
    for step in range(1,a.steps+1):
        if (step-1)%60==0:
            itr=torch.multinomial(wt,60*a.batch,replacement=True).reshape(60,a.batch)
        i=itr[(step-1)%60]
        z,p,hh,mm,dd,tg=d0[i]
        lr=.00105*min(1.,step/130)*(.2+.8*(1+math.cos(math.pi*step/(a.schedule or a.steps)))*.5)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pr=net(z,p,hh,mm,dd)
            ls=obj(pr,tg,dd,hh,a.alpha,a.smooth,a.square)
        ls.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.5)
        opt.step()
        with torch.no_grad():torch._foreach_lerp_(list(ema.values()),list(net.parameters()),.02)
        if step%500==0 or step==a.steps:
            test.load_state_dict({**net.state_dict(),**ema})
            if cut:
                est=infer(test,val)
                u=np.nanmean(masked_stats(np.exp(est)*R[:,None],target,H,D),axis=0)
                scr=u[0]+7.8*u[1]
                print(step,float(ls),u,scr,'s',time.time()-start,flush=True)
            else:
                scr=-step
                print(step,float(ls),'s',time.time()-start,flush=True)
            if scr<best:
                fn='/work/'+a.tag
                best=scr
                torch.save({'config':cfg,'weights':{k:v.detach().cpu() for k,v in test.state_dict().items()}},fn+'.pt.tmp')
                os.replace(fn+'.pt.tmp',fn+'.pt')
                if cut:np.save(fn+'_valpred.npy',est)
if __name__=='__main__':train()
