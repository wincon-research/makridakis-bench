import argparse,copy,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from neural import GPUD,block
from data import Data,Score

class GroupD(GPUD):
    def __init__(self,d,device='cuda',upto=None,ex=1):
        super().__init__(d,device,upto)
        self.ex=ex
        n_it=int(d.codes[:,0].max()+1); n_st=int(d.codes[:,3].max()+1)
        arr=np.full((n_it,n_st),-1,np.int64)
        arr[d.codes[:,0],d.codes[:,3]]=np.arange(d.n)
        if (arr<0).any():
            raise ValueError('Item x store panel must be complete')
        self.board=self.tt(arr,torch.long)
        self.items=self.tt(np.arange(n_it),torch.long)
        self.tstate=self.tt(d.codes[arr[0],4],torch.long)
        self.Y=self.y
        if ex:
            self.lastsale=(torch.where(self.y>0,torch.arange(self.y.shape[0],device=device)[:,None],-1000).to(torch.int16)).cummax(dim=0).values
    def groupfeatures(self,t,I):
        allix=self.board[I]
        ii=allix.flatten()
        ids,s,h,f,b,m=self.features(t,ii)
        if self.ex:
            # Direct stock-out and response-to-price summaries.
            last=(t-1-self.lastsale[t-1,ii].long()).clamp(0,400).float().log1p()
            mx=[]
            for k in [7,14,28,56]:
                z=self.y[t-k:t,ii]
                mx.append((z.amax(0)/(.13+b[:,0])).log1p())
                mx.append((z.float().std(0)/(.13+b[:,0])).log1p())
            pp=self.p[self.pt[t-1],ii]
            q=t+self.ix[28]
            fq=self.p[self.pt[q,None],ii]
            histp=self.p[self.pt[t-1]-torch.arange(12,device=self.device)[:,None],ii]
            cnt=torch.abs(histp[:,None,:]-fq[None,:,:])
            same=(cnt<.005).float().mean(0)
            dp=torch.log((fq+.2)/(pp+.2))
            rp=(histp.mean(0)+.2)
            fr=torch.log((fq+.2)/rp)
            wk=(self.sp[t-(7*torch.arange(12,device=self.device))[:,None],ii]-self.sp[t-7-(7*torch.arange(12,device=self.device))[:,None],ii])/7.
            sim=(-cnt/(.13+histp[:,None,:]*.1)).exp()
            pr_level=((sim*wk[:,None,:]).sum(0)/(sim.sum(0)+.1)/(.16+b[:,0])).log1p()
            Q=q-7*(self.ix[28]//7+1)
            lagq=Q[None,:,None]-7*torch.arange(13,device=self.device)[:,None,None]
            qsn=self.snap[ids[:,4],q[:,None]]
            ysn=self.snap[ids[:,4],lagq]
            hys=self.y[lagq,ii]
            hsn=(ysn==qsn[None,:,:])
            sl=(((hys*hsn).sum(0)+b[:,0])/(hsn.sum(0)+1)/(.15+b[:,0])).log1p()
            f=torch.cat([f,torch.stack([same,dp,fr,pr_level,sl],-1).transpose(0,1)],-1)
            s=torch.cat([s,torch.stack([last]+mx,-1)],-1)
        return tuple(a.reshape(*allix.shape,*a.shape[1:]) for a in [ids,s,h,f,b,m])

class GroupNet(nn.Module):
    def __init__(self,sizes,ds,dh,df,width=96,attention=1):
        super().__init__()
        self.width=width;self.attention=attention
        emsize=[24,8,4,10,5]
        self.emb=nn.ModuleList([nn.Embedding(k,j) for k,j in zip(sizes,emsize)])
        self.st=nn.Sequential(block(ds+sum(emsize),width,.06),block(width,width,.08))
        self.hist=nn.Sequential(block(dh,width,.09),nn.Linear(width,width))
        self.feat=nn.Sequential(nn.Linear(df,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48))
        if attention:
            self.att=nn.MultiheadAttention(width,4,dropout=.06,batch_first=True)
        self.joint=nn.Sequential(block(width*2,width,.06),block(width,width,.06))
        self.clf=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,1))
        self.lin=nn.Linear(width,40)
        self.dec=nn.Sequential(nn.Linear(48+24+40,96),nn.SiLU(),nn.Dropout(.085),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.favg=nn.Linear(48,24)
        self.card=nn.Linear(width,24)
        self.sbc=nn.Sequential(nn.Linear(24+24,48),nn.SiLU(),nn.Linear(48,1))
    def forward(self,ids,s,h,f,b,m):
        cat=torch.cat([s]+[l(ids[...,i]) for i,l in enumerate(self.emb)],-1)
        z=self.st(cat)+self.hist(h)
        if self.attention:
            msg,_=self.att(z,z,z,need_weights=False)
        else:
            msg=z.mean(1,keepdim=True).expand_as(z)
        j=self.joint(torch.cat([z,msg],-1))
        level=self.clf(j).float()
        zt=self.feat(f)
        fj=self.favg(zt).mean(1)
        sy=self.card(j).mean(1)
        shared=self.sbc(torch.cat([fj,sy[:,None,:].expand(-1,zt.shape[2],-1)],-1)).squeeze(-1).float()
        ds=torch.cat([zt,fj[:,None,:,:].expand(-1,s.shape[1],-1,-1),self.lin(j)[:,:,None,:].expand(-1,-1,zt.shape[2],-1)],-1)
        dec=self.dec(ds).squeeze(-1).float()
        mu=torch.exp((level+dec+shared[:,None,:]).clamp(-5,4.5))
        return b*mu*m

def build(d,g,width=96,attention=1):
    ff=g.groupfeatures(g.upto,g.items[:2])
    return GroupNet(np.max(d.codes,axis=0)+1,ff[1].shape[-1],ff[2].shape[-1],ff[3].shape[-1],width,attention).to(g.device)

def predict(d,g,m,cut):
    m.eval()
    out=np.zeros((d.n,d.h),np.float32)
    with torch.no_grad(),torch.autocast(g.device,torch.bfloat16,enabled=g.device=='cuda'):
        for ii in g.items.split(128):
            p=m(*g.groupfeatures(cut,ii))
            out[g.board[ii].cpu().numpy().ravel()]=p.reshape(-1,d.h).cpu().numpy()
    return out

def save_eval(d,g,m,valid,cut,step,stem,width,attention,ex):
    vals=[]
    for c in valid:
        pr=predict(d,g,m,c)
        np.save(f'/tmp/{stem}_{step}_{c}.npy',pr)
        if c+d.h<=d.t:
            vals.append(Score(d,c)(pr))
    torch.save(dict(state=m.state_dict(),width=width,attention=attention,ex=ex),f'/work/{stem}{step}.pt' if cut==d.t else f'/tmp/{stem}{step}.pt')
    print('EVAL',stem,step,vals,flush=True)

def fit(d,cut,valid,stem,steps=6000,seed=492,width=96,ng=96,multi=2,loss='mix',attention=1,ex=1,lookback=1000,pretrain=None,ema=.993):
    g=GroupD(d,upto=max([cut]+valid),ex=ex)
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    m=build(d,g,width,attention)
    if pretrain:m.load_state_dict(torch.load(pretrain,map_location='cuda')['state'])
    shadow=copy.deepcopy(m).eval().requires_grad_(False)
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.018,fused=True)
    t0=time.time()
    dates=np.arange(max(800,cut-lookback),cut-27)
    prob=np.exp2((dates-cut)/480);prob/=prob.sum()
    score=Score(d,cut)
    bb=int(d.bounds[-2]);wt=score.coeff[bb:]*np.sqrt(score.scale[bb:])
    pw=g.tt(np.clip(wt/wt.mean(),.05,12).astype(np.float32)**(.42))
    hpre=.0015 if pretrain is None else .00052
    sm=torch.stack([(g.tstate==u).float() for u in range(int(g.tstate.max())+1)],dim=-1)
    ih=g.ix[28]
    for s in range(1,steps+1):
        I=torch.randint(len(g.items),(ng,),device=g.device); cho=rng.choice(dates,multi,p=prob)
        X=[];YY=[];pp=[]
        for it,t in zip(I.tensor_split(multi),cho):
            t=int(t)
            X.append(g.groupfeatures(t,it))
            idx=g.board[it]
            YY.append(g.y[(t+ih)[None,None,:],idx[:,:,None]])
            pp.append(pw[idx])
        fe=[torch.cat(k,0) for k in zip(*X)]
        ys=torch.cat(YY);bw=torch.cat(pp)
        m.train()
        with torch.autocast('cuda',torch.bfloat16):
            pr=m(*fe)
            scal=.55+fe[-2]
            z=pr.clamp_min(.0003)/scal; de=ys/scal
            ls=z.pow(.8)/.8+de*z.pow(-.2)/.2
            point=(ls*bw[:,:,None]).mean()
        if loss=='mix':
            er=pr-ys
            mult=(.60+fe[-2].mean(1)).rsqrt()
            ix=er.sum(1)/(1+fe[-2].sum(1)).pow(.64)
            a=((ix.square().mean(1)+.06).sqrt()*bw.mean(1)).mean()
            z1=(er/scal.pow(.73)).square().mean(2)
            lo=((z1+.1).sqrt()*bw).mean()
            wk=((er.reshape(*er.shape[:2],4,7).mean(-1)/scal).square().mean(2)+.10).sqrt()
            st=torch.einsum('bsd,sk->bkd',er,sm)
            statep=torch.einsum('bsd,sk->bkd',fe[-2],sm)
            ar=(((st/(1+statep).pow(.72)).square().mean(-1)+.09).sqrt()*bw.mean(1,keepdim=True)).mean()
            L=.76*point+.15*a+.09*lo+.07*ar+.04*(wk*bw).mean()
        elif loss=='item':
            e=pr-ys
            er=e.sum(1)/(1+fe[-2].sum(1)).pow(.74)
            a=((er.square().mean(1)+.12).sqrt()*bw.mean(1)).mean()
            L=.65*point+.35*a
        else:L=point
        opt.zero_grad(set_to_none=True)
        L.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        for p in opt.param_groups:
            p['lr']=hpre*min(1,s/100)*(.22+.78*np.cos(.5*np.pi*s/steps))
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(shadow.parameters()),list(m.parameters()),max(1-ema,1/(s+1)))
        if s%250==0: print(stem,s,round(float(L),4),round(time.time()-t0,2),flush=True)
        if s in [1000,2350,4000,steps]:
            save_eval(d,g,shadow,valid,cut,s,stem,width,attention,ex)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lag',type=int,default=84);p.add_argument('--eval',type=int,nargs='*',default=[84,56,28])
    p.add_argument('--stem',default='gn');p.add_argument('--steps',type=int,default=6000);p.add_argument('--seed',type=int,default=492)
    p.add_argument('--width',type=int,default=96);p.add_argument('--ng',type=int,default=96);p.add_argument('--multi',type=int,default=2)
    p.add_argument('--loss',default='mix');p.add_argument('--att',type=int,default=1);p.add_argument('--ex',type=int,default=1)
    p.add_argument('--lookback',type=int,default=1000);p.add_argument('--pretrain');p.add_argument('--ema',type=float,default=.993)
    a=p.parse_args()
    d=Data('/task',True)
    fit(d,d.t-a.lag,[d.t-l for l in a.eval],a.stem,a.steps,a.seed,a.width,a.ng,a.multi,a.loss,a.att,a.ex,a.lookback,a.pretrain,a.ema)
