"""Learn a historical-window similarity kernel jointly with a parametric global forecaster."""
import os,math,torch,numpy as np
from torch import nn
from torch.nn import functional as F
from data import cached
from neural2 import HData,Res
from neural import errors
ROOT=os.path.dirname(os.path.abspath(__file__))
FAM={'YEARLY':(32,128),'MONTHLY':(132,192),'QUARTERLY':(64,144),'DAILY':(84,128),'HOURLY':(336,192),'WEEKLY':(156,128)}
def pool(z,k):return F.adaptive_avg_pool1d(z[:,None],k)[:,0] if z.size(-1)>k else z
class Kernel(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;w=c['w'];h=c['h'];s=c['s'];L=c['L']
        self.cat=nn.Embedding(6,5);self.coh=nn.Embedding(100,8)
        self.phase=nn.Embedding(max(1,s),4)
        tmp=torch.ones(3,L);j=torch.zeros(3,dtype=torch.long);t=j+L
        f=self.features(tmp,t,j,t.float(),j,t)[0]
        self.m=nn.Sequential(nn.Linear(f.size(1),w),nn.LayerNorm(w),nn.SiLU(),Res(w,.12),Res(w,.12),nn.LayerNorm(w))
        self.key=nn.Linear(w,48);self.base=nn.Linear(w,h+2);self.gate=nn.Linear(w,3)
        self.res=nn.Sequential(nn.Linear(w+2*h+4,w),nn.LayerNorm(w),nn.SiLU(),nn.Linear(w,h))
        for m in [self.res[-1],self.base]:
            nn.init.normal_(m.weight,std=.003);nn.init.zeros_(m.bias)
    def features(self,x,end,cat,sd,coh,n):
        c=self.c;h,s,L=c['h'],c['s'],c['L']
        log=c.get('log',False);a=x.clamp_min(.01).log() if log else x
        last=a[:,-1:]
        dx=torch.diff(a);mean=torch.mean
        sc=(.55*dx[:,-max(h*2,8):].abs().mean(1)+.45*dx.abs().sum(1)/(end-1).clamp(1,L-1))*min(h**.5,3.)
        sc=sc[:,None]+(.002 if log else .002*last.abs()+.00001)
        z=((a-last)/sc).clamp(-80,80)
        V=[pool(z,min(60,L)),z[:,-min(L,max(12,h*2)):],pool(torch.diff(z),min(30,L-1))]
        sea=torch.zeros_like(z)
        if s>1:
            cyc=L//s;u=z[:,-cyc*s:].reshape(-1,cyc,s);ds=u-u.mean(2,keepdim=True);age=torch.arange(cyc-1,-1,-1,device=x.device)[None,:];mask=(end[:,None]/s-age).clamp(0,1)
            for decay in [2.5,8.]:
                w=.5**(age/decay)*mask;pat=(w[:,:,None]*ds).sum(1)/(w.sum(1,keepdim=True)+.6)
                V.append(pat);sea=sea+.5*pat.repeat(1,(L+s-1)//s)[:,-L:]
        u=z-sea;V.append(pool(u,min(40,L)))
        eps=1e-5;sigma=sc[:,0];lastx=x[:,-1]
        ext=[]
        for k in [4,8,h+2,2*h,4*h,L]:
            k=min(k,L);q=u[:,-k:];dx1=torch.diff(a[:,-k:])
            slope=-q[:,:max(1,k//3)].mean(1)+q[:,-max(1,k//3):].mean(1)
            ext.extend([q.mean(1),q.std(1,unbiased=False),slope/k*4,dx1.abs().mean(1)/sigma,(dx1>0).float().mean(1)*2-1,(dx1==0).float().mean(1)])
        drift=(u[:,-max(2,h//2):].mean(1)-u[:,-min(2*h,L):-h].mean(1))/(1.3*h)
        base=(.45*drift[:,None]*torch.arange(1,h+1,device=x.device)[None,:]+.5*u[:,-1:]+.3*u[:,-min(3,h):].mean(1,keepdim=True)+.2*u[:,-min(h//2+1,L):].mean(1,keepdim=True))
        if s>1:base=base+sea[:,-s:].repeat(1,(h+s-1)//s)[:,:h]*.85
        V.extend([torch.stack(ext,1),base])
        f=torch.cat([torch.asinh(torch.cat(V,1)),self.cat(cat),self.coh(coh),self.phase(end%max(1,s)),
            torch.stack([(lastx.abs()+1).log()*.3-2.4,end.float().log()*.4-1,n.float().log()*.4-1,
            ((sd+.1)/(lastx.abs()+1)).log().clamp(-11,2)*.3,(sigma/(torch.ones_like(sigma) if log else lastx.abs()+.1)).log().clamp(-11,2)*.3,(x[:,-min(24,L):]-x[:,-min(24,L):].round()).abs().mean(1)],1)],1)
        return f,base,last,sc
    def encode(self,data,ii,e,truth):
        x,e,cat,sd,y=data.window(ii,e,self.c['L'],truth)
        f,b,last,sc=self.features(x,e,cat,sd,data.coh[ii],data.obs[ii])
        enc=self.m(f);k=F.normalize(self.key(enc),dim=1)
        delta=self.base(enc);h=self.c['h'];t=torch.arange(1,h+1,device=x.device)[None]/h
        b=b+delta[:,:h]+delta[:,h:h+1]+delta[:,-1:]*t
        yy=((y.clamp_min(.01).log() if self.c.get('log') else y)-last)/sc if truth else None
        return k,enc,b,yy,y,sd,last,sc
    def decode(self,enc,b,key,sim,idx,mkey,by,raw):
        sim=sim.float();gate=self.gate(enc)
        # kernel bandwidth varies by query and neighbor density
        band=(sim[:,:1]-sim[:,-1:]).clamp_min(.004)
        w=((sim-sim[:,:1])/band*(1.+3*gate[:,0:1].sigmoid())).softmax(1).unsqueeze(2)
        # transport standardized residuals and levels between forecast contexts
        Y=by[idx].float();raw=raw[idx].float()
        def robust(v):
            cen=(w*v).sum(1)
            for _ in range(2):
                ww=w/(.25+(v-cen[:,None]).abs());cen=(ww*v).sum(1)/ww.sum(1).clamp_min(1e-7)
            return cen
        u1=robust(Y);u2=robust(raw)
        f=torch.cat([enc,u1.clamp(-20,20),(u2-b).clamp(-20,20),sim[:,:1],sim[:,-1:],w.max(1).values,band],1)
        adj=self.res(f)
        out=b + .35*adj + gate[:,1:2].sigmoid()*u1 + .4*gate[:,2:3].sigmoid()*(u2-b)
        return out,u2
def sample(d,n,gen=None):
    em=d.obs-d.h;eligible=torch.where(em>=4)[0];ii=eligible[torch.randint(len(eligible),(n,),device=d.device,generator=gen)]
    em=em[ii];back=(em-4).clamp_min(0);back=torch.where(torch.rand(n,device=d.device,generator=gen)<.50,back.clamp(max=4*d.h),back)
    e=em-(torch.rand(n,device=d.device,generator=gen)*(back+1)).long();return ii,e
@torch.no_grad()
def memory(net,d,n,gen=None):
    key=[];res=[];raw=[]
    ii,e=sample(d,n,gen)
    for i,t in zip(ii.split(4096),e.split(4096)):
        k,enc,b,yy,_,_,_,_=net.encode(d,i,t,True)
        key.append(k.half());res.append((yy-b).clamp(-40,40).half());raw.append(yy.clamp(-50,50).half())
    return torch.cat(key),torch.cat(res),torch.cat(raw),ii,e
def transform(z,last,sc,log):
    p=last+sc*z
    return p.clamp(-8,18).exp() if log else p
@torch.no_grad()
def family_predict(net,d,off=0,memsz=96000,reps=2,metric=False):
    p=[];vals=[];net.eval();dev=d.device;gen=torch.Generator(device=dev).manual_seed(7892)
    mems=[memory(net,d,memsz,gen) for _ in range(reps)];h=d.h
    for ii in torch.arange(d.N,device=dev).split(256):
        k,enc,b,_,y,sd,last,sc=net.encode(d,ii,d.n[ii]-off,off>0)
        preds=[]
        for mk,by,yy,mi,mt in mems:
            sim=k.half()@mk.T
            dists,idx=sim.topk(96,dim=1)
            z,_=net.decode(enc,b,k,dists,idx,mk,by,yy)
            preds.append(transform(z,last,sc,net.c.get('log',False)))
        pr=torch.stack(preds).mean(0);p.append(pr.cpu().numpy())
        if metric:vals.append(torch.stack(errors(pr,y,sd),1).cpu().numpy())
    if metric:
        v=np.concatenate(vals);return np.concatenate(p),v[np.isfinite(v).all(1)].mean(0)
    return np.concatenate(p)
def train(g,full,seed,var,iters):
    import copy
    torch.manual_seed(seed);torch.set_float32_matmul_precision('high');torch.set_num_threads(1)
    d=HData(cached(g));h=d.h;off=0 if full else h;d.setup(off);L,w=FAM[g];c=dict(h=h,s=d.s,L=L,w=w,log=var=='log')
    net=Kernel(c).cuda();ema=copy.deepcopy(net);pp=list(net.parameters());ep=list(ema.parameters())
    opt=torch.optim.AdamW(pp,lr=.0007,weight_decay=.01,fused=True)
    best=1e15
    for it in range(1,iters+1):
        if (it-1)%40==0:
            net.eval();mk,by,raw,mi,mt=memory(net,d,32768)
        ii,e=sample(d,512);net.train()
        k,enc,b,yy,y,sd,last,sc=net.encode(d,ii,e,True)
        with torch.no_grad():
            ss=k.detach().half()@mk.T;ss.masked_fill_(mi[None,:]==ii[:,None],-1);idx=ss.topk(80,dim=1).indices
        sim=(k[:,None,:]*mk[idx].float()).sum(2)
        z,u=net.decode(enc,b,k,sim,idx,mk,by,raw)
        def loss(z):
            pr=transform(z,last,sc,c['log']);err=(y-pr).abs()
            return (2*err/(pr.abs()+y.abs()).clamp_min(.0001)).mean()/.14+(err.mean(1)/(sd+.0015*(last[:,0].exp() if c['log'] else last[:,0].abs())+.001)).mean()/1.9
        lossval=loss(z)+.24*loss(b)+.15*loss(u)
        opt.zero_grad(set_to_none=True);lossval.backward();torch.nn.utils.clip_grad_norm_(pp,2.);opt.step()
        for gr in opt.param_groups:gr['lr']=min(1.,it/40)*(.000075+.00065*(1+math.cos(math.pi*it/iters))/2)
        with torch.no_grad():torch._foreach_lerp_(ep,pp,max(.009,1/(it+1)))
        if it%500==0 or it==iters:
            if off:
                p,v=family_predict(ema,d,off,56000,1,True);sco=v[0]/14+v[1]/1.9;print(g,var,it,v,flush=True)
            else:sco=-it
            if sco<best:
                best=sco;tag=f'{g}_fam_{var}_{seed}'+('_full' if full else '')
                torch.save((c,ema.state_dict()),ROOT+'/models/'+tag+'.pt')
                if off:np.save('/tmp/research/'+tag+'.npy',p)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--groups',nargs='+',default=list(FAM));ap.add_argument('--var',default='raw');ap.add_argument('--iters',type=int,default=3000);ap.add_argument('--seed',type=int,default=34);ap.add_argument('--full',action='store_true');a=ap.parse_args()
 for g in a.groups:train(g,a.full,a.seed,a.var,a.iters)
