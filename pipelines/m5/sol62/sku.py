import argparse,copy,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from neural import block
from data import Data,Score

class SkuData:
    def __init__(self,d,upto=None,device='cuda'):
        self.d=d;self.device=device
        self.upto=d.t if upto is None else upto
        lo,mid,hi=d.bounds[9:12]
        self.level0=int(mid-lo);self.n=int(hi-lo)
        self.A=d.mat[lo:hi]
        def t(x,typ=None):return torch.as_tensor(x,dtype=typ,device=device)
        self.t=t
        first=self.A.indices[self.A.indptr[:-1]]
        isprior=np.arange(self.n)>=self.level0
        codes=np.concatenate([d.codes[first,:3],np.where(isprior,d.codes[first,4]+1,0)[:,None]],axis=1)
        self.codes=t(codes,torch.long); self.ncodes=np.max(codes,axis=0)+1
        self.itemmap=t(d.group[9,first],torch.long)
        self.y=t(np.ascontiguousarray((self.A@d.y[:,:self.upto]).T))
        self.cs=F.pad(self.y.cumsum(0),(0,0,1,0))
        self.zc=F.pad((self.y>0).float().cumsum(0),(0,0,1,0))
        self.pr=p=np.ascontiguousarray(d.wprice)
        available=(p>0).astype(np.float32)
        nums=self.A@available
        den=np.asarray(self.A.sum(1)).ravel()
        cavg=(self.A@p)/np.maximum(nums,1)
        far=np.maximum.accumulate(p,axis=1)
        pratio=p/np.maximum(.05,far)
        pavg=(self.A@pratio)/np.maximum(nums,1)
        disc=(self.A@((pratio>0)&(pratio<.91)).astype(np.float32))/np.maximum(nums,1)
        cov2=(self.A@(p*p))/np.maximum(nums,1)
        spread=np.sqrt(np.maximum(0,cov2-cavg*cavg))/np.maximum(.05,cavg)
        self.avgp=t(np.ascontiguousarray(cavg.T));self.ratp=t(np.ascontiguousarray(pavg.T))
        self.disc=t(np.ascontiguousarray(disc.T));self.spread=t(np.ascontiguousarray(spread.T))
        self.avail=t(np.ascontiguousarray((nums/den[:,None]).T))
        wk=t(d.week,torch.long);self.wk=wk
        sy=d.cal.date.dt.dayofyear.values/365.25; dm=d.cal.date.dt.day.values
        x=[np.eye(7,dtype=np.float32)[d.wday]]
        eu=d.event
        for sh in [-3,-2,-1,0,1,2,3]:
            x.append(eu[np.clip(np.arange(len(eu))+sh,0,len(eu)-1)])
        bas=[dm/31,(dm<=3).astype(float),(dm>=26).astype(float),np.sin(2*np.pi*(dm-1)/31),np.cos(2*np.pi*(dm-1)/31)]
        bas +=[f(*[2*np.pi*sy*hh]) for hh in [1,2] for f in [np.sin,np.cos]]
        x.append(np.stack(bas,axis=-1))
        self.cf=t(np.concatenate(x,axis=-1).astype(np.float32))
        sp=self.A@np.eye(d.snap.shape[0])[d.codes[:,4]]
        sp/=np.maximum(sp.sum(1,keepdims=True),1)
        self.snap=t((sp@d.snap).T.astype(np.float32))
        self.ar=t(np.arange(self.n),torch.long)
        self.ha=t(np.arange(d.h),torch.long)
        self.s56=t(np.arange(56),torch.long)
        self.wi=t(np.arange(26),torch.long)
        self.age=(self.avail>0).float().argmax(0)
    def get(self,c,i):
        q=c+self.ha
        mp=self.itemmap[i]
        cs=self.cs;y=self.y;z=self.zc
        aux=[]
        def win(k,end=c,j=i,p=cs):
            return (p[end,j]-p[end-k,j])/k
        m28,m56,m91=[win(j) for j in [28,56,91]]
        base=.085+.5*m28+.3*m56+.2*m91
        sc=base+.38
        log=lambda x:torch.log1p(x.clamp_min(0)/sc)
        ms=[win(k) for k in [1,3,7,14,28,56,91,182,364]]
        ss=[log(a) for a in ms]+[sc.log()]+[win(a,p=z) for a in [7,28,91]]
        ss += [log(win(k,c-k)) for k in [7,14,28,56]]
        pp=self.avgp[self.wk[c-1],i]
        ss += [pp.log1p(),self.ratp[self.wk[c-1],i],self.disc[self.wk[c-1],i],self.spread[self.wk[c-1],i],
               (self.wk[c-1]-self.age[i]).clamp_min(0).float().log1p()/5]
        it91=win(91,j=mp)
        for j in [7,14,28,56,91,182]:
            iv=win(j,j=mp)
            ss.append(((iv+.3)/(it91+.3)).log())
        ppq=self.avgp[self.wk[q,None],i]
        ppast=self.avgp[self.wk[(q-7).clamp_min(0),None],i]
        ff=[ppq.log1p(),((ppq+.05)/(pp+.05)).log(),((ppq+.05)/(ppast+.05)).log(),
            self.ratp[self.wk[q,None],i],self.disc[self.wk[q,None],i],self.spread[self.wk[q,None],i],
            self.avail[self.wk[q,None],i]]
        ff += [self.snap[(q+j).clamp(0,len(self.snap)-1)[:,None],i] for j in [-3,-2,-1,0,1,2,3]]
        delta=q-7*(self.ha//7+1)
        for j in [4,8,13,26]:
            ix=delta[:,None]-7*self.wi[None,:j]
            ff.append(log(y[ix[:,:,None],i].mean(1)))
            if j in [8,26]:
                vf=y[ix[:,:,None],mp].mean(1)
                ff.append(((vf+.1)/(win(j*7,j=mp)+.1)).log())
        h0=log(y[(c-56+self.s56)[:,None],i]).T
        for j in [364,728]:
            if c-j>62:
                k=q-j
                for w,offset in [(7,4),(21,11),(42,21)]:
                    ff.append(log(win(w,(k+offset)[:,None])))
                itold=win(56,c-j,j=mp)
                itsoon=win(21,(k+11)[:,None],j=mp)
                ff.append(((itsoon+.15)/(itold+.15)).log())
                ss += [log(win(56,c-j)),log(win(28,c-j+28))]
            else:
                ff.extend([torch.zeros_like(ppq)]*4)
                ss.extend([torch.zeros_like(base)]*2)
        h1=log(y[(c-364-14+self.s56)[:,None],i]).T
        tx=torch.cat([torch.stack(ff,-1).transpose(0,1),self.cf[q][None,:,:].expand(len(i),-1,-1)],-1)
        ss=torch.stack(ss,-1)
        hx=torch.cat([h0,h1],-1)
        return self.codes[i],ss,hx,tx,base[:,None],self.avail[self.wk[q,None],i].T>0

class SkuNet(nn.Module):
    def __init__(self,sizes,ds,dh,df,width=100):
        super().__init__()
        self.emb=nn.ModuleList([nn.Embedding(int(sz),hh) for sz,hh in zip(sizes,[24,8,6,8])])
        self.enc=nn.Sequential(block(ds+46,width,.065),block(width,width,.07))
        self.encoder=nn.Sequential(block(dh,64,.08),nn.Linear(64,width))
        self.proj=nn.Linear(width,48)
        self.level=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,1))
        self.f=nn.Sequential(nn.Linear(df,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48))
        self.day=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Dropout(.075),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,ids,s,h,x,b,m):
        sy=self.enc(torch.cat([s]+[l(ids[:,k]) for k,l in enumerate(self.emb)],-1))+.6*self.encoder(h)
        s=self.proj(sy)[:,None,:].expand(-1,x.shape[1],-1)
        z=self.day(torch.cat([s,self.f(x)],-1)).squeeze(-1).float()+self.level(sy).float()
        return b*torch.exp(z.clamp(-4.2,4.))*m

def build(g,width=100):
    _,s,h,f,_,_=g.get(g.upto,g.ar[:3])
    return SkuNet(g.ncodes,s.shape[-1],h.shape[-1],f.shape[-1],width).to(g.device)
def predict(g,m,c):
    m.eval()
    with torch.no_grad(),torch.autocast(g.device,torch.bfloat16,enabled=g.device=='cuda'):
        return np.concatenate([m(*g.get(c,ix)).cpu().numpy() for ix in g.ar.split(1536)])

def fit(d,cut,valid,steps=4500,stem='sku',width=100,seed=812,batch=1152):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    g=SkuData(d,max([cut]+valid))
    m=build(g,width)
    sm=copy.deepcopy(m).requires_grad_(False)
    opt=torch.optim.AdamW(m.parameters(),lr=.00165,weight_decay=.012,fused=True)
    dates=np.arange(max(cut-1050,800),cut-27)
    pr=np.exp2((dates-cut)/470);pr/=pr.sum()
    sv=Score(d,cut)
    coef=sv.coeff[d.bounds[9]:d.bounds[11]]
    cw=g.t((coef*np.sqrt(sv.scale[d.bounds[9]:d.bounds[11]])).astype(np.float32))
    pw=(cw/cw.mean()).clamp(.05,12).pow(.38)
    t0=time.time()
    for i in range(1,steps+1):
        ts=rng.choice(dates,2,p=pr)
        xx=[];yy=[];ww=[]
        for t in ts:
            t=int(t)
            ix=torch.randint(g.n,(batch//2,),device=g.device)
            xx.append(g.get(t,ix));yy.append(g.y[(t+g.ha)[:,None],ix].T)
            ww.append(pw[ix])
        fe=[torch.cat(tt,0) for tt in zip(*xx)]
        ys=torch.cat(yy);wt=torch.cat(ww)
        m.train()
        with torch.autocast('cuda',torch.bfloat16):
            p=m(*fe)
        den=.85+fe[-2]
        z=p.clamp_min(.0002)/den;yt=ys/den
        he=(p-ys)/den.pow(.78)
        vv=(he.square().mean(1)+.08).sqrt()
        ls=(z.pow(.8)/.8+yt*z.pow(-.2)/.2).mean(1)
        wk=he.reshape(-1,4,7).mean(-1)
        loss=((.7*ls+.20*vv+.10*(wk.square().mean(-1)+.05).sqrt())*wt).mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        for pg in opt.param_groups:pg['lr']=.00165*min(1,i/100)*(.25+.75*np.cos(.5*np.pi*i/steps))
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(sm.parameters()),list(m.parameters()),max(.008,1/(i+1)))
        if i%400==0:print(stem,i,round(float(loss),4),round(time.time()-t0,2),flush=True)
        if i in [1300,2700,steps]:
            for c in valid:
                p=predict(g,sm,c)
                np.save(f'/tmp/{stem}_{i}_{c}.npy',p)
                if c+d.h<=d.t:
                    sc=Score(d,c);a,b=d.bounds[9:11+1:2]
                    err=np.sqrt(((p-sc.actual[a:b])**2).mean(1))*sc.coeff[a:b]
                    print('EVAL',i,c,[12*err[:g.level0].sum(),12*err[g.level0:].sum()],flush=True)
            if cut==d.t:torch.save(dict(state=sm.state_dict(),width=width),f'/work/{stem}{i}.pt')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--lag',type=int,default=84);ap.add_argument('--eval',type=int,nargs='*',default=[84,56,28])
    ap.add_argument('--steps',type=int,default=4500);ap.add_argument('--width',type=int,default=100)
    ap.add_argument('--stem',default='sku');ap.add_argument('--seed',type=int,default=812)
    a=ap.parse_args()
    d=Data('/task',True)
    fit(d,d.t-a.lag,[d.t-l for l in a.eval],a.steps,a.stem,a.width,a.seed)
