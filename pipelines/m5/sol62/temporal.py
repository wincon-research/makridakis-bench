import argparse,copy,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from neural import GPUD,block
from data import Data,Score

class TemporalContext(GPUD):
    def __init__(self,d,device='cuda',upto=None):
        super().__init__(d,device,upto)
        self.hist_ix=torch.arange(-112,0,device=device)
        sun=np.stack([np.sin(2*np.pi*d.wday/7),np.cos(2*np.pi*d.wday/7),d.cal.date.dt.day.values/31.],-1).astype(np.float32)
        self.period=self.tt(sun)
        self.hist_ev=self.tt(d.event[:,-4:])
    def get(self,t,i):
        ids,s,h,f,b,mask=self.features(t,i,self.d.h)
        q=t+self.hist_ix
        yy=self.y[q[:,None],i]
        bp=self.p[self.pt[q,None],i]
        pr=self.p[self.pt[t-1],i]
        promo=torch.log((bp+.05)/(pr+.05)).clamp(-1.75,1.75)
        avail=(bp>0).float()
        relative=torch.log1p((yy/(b[:,0]+.14)).clamp_max(65.))
        snap=self.snap[ids[:,4],q[:,None]]
        price=torch.log1p(bp)
        x=[relative,price,avail,promo,snap]
        for gi,ag,co in self.g[-2:]:
            row=gi[i]
            vs=(co[t,row]-co[t-84,row])/84.
            rs=((ag[q[:,None],row]+.26)/(vs+.26)).log()
            x.append(rs.clamp(-2.5,2.5))
        de=torch.stack(x,dim=-1).transpose(0,1)
        det=torch.cat([self.period[q],self.hist_ev[q]],-1)[None,:,:].expand(len(i),-1,-1)
        hx=torch.cat([de,det],-1)
        hx=hx.reshape(len(i),16,7*hx.shape[-1])
        return ids,s,h[:,56:],hx,f,b,mask
    def build(self,width=96,depth=2):
        fe=self.get(self.upto,self.i[:2])
        return PatchNet(np.max(self.d.codes,axis=0)+1,fe[1].shape[-1],fe[2].shape[-1],fe[3].shape[-1],fe[4].shape[-1],width,depth).to(self.device)

class PatchBlock(nn.Module):
    def __init__(self,k,heads=4):
        super().__init__()
        self.a=nn.MultiheadAttention(k,heads,dropout=.08,batch_first=True)
        self.ln=nn.LayerNorm(k)
        self.ln2=nn.LayerNorm(k)
        self.mlp=nn.Sequential(nn.Linear(k,k*2),nn.SiLU(),nn.Dropout(.10),nn.Linear(k*2,k),nn.Dropout(.08))
    def forward(self,h):
        x=self.ln(h)
        z,_=self.a(x,x,x,need_weights=False)
        a=h+z
        return a+self.mlp(self.ln2(a))

class PatchNet(nn.Module):
    def __init__(self,sizes,ds,dy,dh,df,width=96,depth=2):
        super().__init__()
        em=[22,7,5,8,5]
        self.emb=nn.ModuleList([nn.Embedding(k,n) for k,n in zip(sizes,em)])
        pw=64
        self.pat=nn.Linear(dh,pw)
        self.pos=nn.Parameter(torch.randn(16,pw)*.038)
        self.blocks=nn.Sequential(*[PatchBlock(pw) for _ in range(depth)])
        self.year=nn.Sequential(block(dy,40,.11),nn.Linear(40,24))
        self.mlp=nn.Sequential(block(ds+sum(em)+3*pw+24,width,.07),block(width,width,.08))
        self.f=nn.Sequential(nn.Linear(df,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,44))
        self.level=nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,1))
        self.grow=nn.Sequential(nn.Linear(width,40),nn.SiLU(),nn.Linear(40,4))
        self.hid=nn.Linear(width,52)
        self.g=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Dropout(.08),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,ids,s,year,h,f,b,mask):
        z=self.blocks(self.pat(h)+self.pos[None,:,:])
        xp=torch.cat([z[:,-1],z[:,-4:].mean(1),z[:,:-4].mean(1),self.year(year),s]+[e(ids[:,j]) for j,e in enumerate(self.emb)],-1)
        ds=self.mlp(xp)
        ff=self.f(f)
        ac=self.g(torch.cat([self.hid(ds)[:,None,:].expand(-1,f.shape[1],-1),ff],-1)).squeeze(-1).float()
        sg=self.grow(ds).float().repeat_interleave(7,dim=-1)
        ell=self.level(ds).float()
        return b*torch.exp((ac+ell+.33*sg).clamp(-4.5,4.5))*mask

def predict(g,m,c):
    m.eval()
    with torch.no_grad(),torch.autocast(g.device,torch.bfloat16,enabled=g.device=='cuda'):
        return np.concatenate([m(*g.get(c,i)).cpu().numpy() for i in g.i.split(1536)])

def train(d,cut,valid,stem,steps=4350,width=96,depth=2,seed=128,batch=896):
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    g=TemporalContext(d,upto=max([cut]+valid));m=g.build(width,depth)
    av=copy.deepcopy(m).requires_grad_(False)
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.022,fused=True)
    ts=np.arange(max(800,cut-1000),cut-27)
    pw=np.exp2((ts-cut)/500);pw/=pw.sum()
    v0=Score(d,cut)
    wt=v0.coeff[d.bounds[-2]:]*np.sqrt(v0.scale[d.bounds[-2]:])
    w=g.tt(np.clip(wt/wt.mean(),.07,10).astype(np.float32)**.45)
    t0=time.time()
    for step in range(1,steps+1):
        t1,t2=rng.choice(ts,2,p=pw)
        ii=torch.randint(d.n,(batch,),device=g.device)
        X=[];Y=[]
        for t,ix in zip([int(t1),int(t2)],ii.split(batch//2)):
            X.append(g.get(t,ix))
            Y.append(g.y[(t+g.ix[28])[:,None],ix].T)
        f=[torch.cat(l,0) for l in zip(*X)]
        y=torch.cat(Y)
        m.train()
        with torch.autocast('cuda',torch.bfloat16):
            p=m(*f)
        den=.42+f[-2]
        z=p.clamp_min(.0003)/den
        yr=y/den
        a=(z.pow(.79)/.79+yr*z.pow(-.21)/.21).mean(1)
        error=(p-y)/den.pow(.79)
        bx=(error.square().mean(1)+.08).sqrt()
        wk=(error.reshape(-1,4,7).mean(-1).square().mean(-1)+.06).sqrt()
        l=((.78*a+.17*bx+.10*wk)*w[ii]).mean()
        opt.zero_grad(set_to_none=True);l.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        for pm in opt.param_groups:pm['lr']=.0015*min(1,step/100)*(.22+.78*np.cos(.5*np.pi*step/steps))
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(av.parameters()),list(m.parameters()),max(.008,1/(step+1)))
        if step%350==0:print(stem,step,round(float(l),4),round(time.time()-t0,2),flush=True)
        if step in [1100,2300,3500,steps]:
            q=[]
            for c in valid:
                p=predict(g,av,c)
                np.save(f'/tmp/{stem}_{step}_{c}.npy',p)
                if c+d.h<=d.t:q.append(Score(d,c)(p))
            print('EVAL',stem,step,q,flush=True)
            if cut==d.t:torch.save(dict(state=av.state_dict(),width=width,depth=depth),f'/work/{stem}{step}.pt')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lag',type=int,default=84);p.add_argument('--eval',type=int,nargs='*',default=[84,56,28])
    p.add_argument('--stem',default='tmpn');p.add_argument('--steps',type=int,default=4050)
    p.add_argument('--width',type=int,default=96);p.add_argument('--depth',type=int,default=2);p.add_argument('--seed',type=int,default=128)
    a=p.parse_args()
    d=Data('/task',True)
    train(d,d.t-a.lag,[d.t-l for l in a.eval],a.stem,a.steps,a.width,a.depth,a.seed)
