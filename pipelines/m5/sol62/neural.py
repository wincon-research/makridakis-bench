import argparse,random,time,os,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from data import Data,Score

def block(a,b,p=.05):
    return nn.Sequential(nn.Linear(a,b),nn.LayerNorm(b),nn.SiLU(),nn.Dropout(p))

class Net(nn.Module):
    def __init__(self,sizes,ds,dh,df,width=96,mode='a'):
        super().__init__()
        self.mode=mode
        emb=[24,8,4,8,4]
        self.emb=nn.ModuleList([nn.Embedding(s,n) for s,n in zip(sizes,emb)])
        self.enc=nn.Sequential(block(ds+sum(emb),width),block(width,width),nn.Linear(width,64),nn.SiLU())
        self.hist=nn.Sequential(nn.Linear(dh,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.07),nn.Linear(64,32),nn.SiLU())
        self.fut=nn.Sequential(nn.Linear(df,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,48))
        self.clf=nn.Sequential(block(96,112),block(112,64),nn.Linear(64,1))
        self.decoder=nn.Sequential(nn.Linear(48+48,96),nn.SiLU(),nn.Dropout(.07),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.lin=nn.Linear(96,48)
        if mode=='b':
            self.decoder=nn.Sequential(nn.Linear(48+48,128),nn.SiLU(),nn.Dropout(.10),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,ids,s,h,f,base,mult):
        z=self.enc(torch.cat([s]+[layer(ids[:,j]) for j,layer in enumerate(self.emb)],-1))
        z=torch.cat([z,self.hist(h)],-1)
        x=self.fut(f)
        level=self.clf(z).float()
        dec=self.decoder(torch.cat([x,self.lin(z)[:,None,:].expand(-1,f.shape[1],-1)],-1)).squeeze(-1).float()
        # The level branch predicts the deseasonalized mean, the daily branch handles calendar/price and short-run deviations.
        norm=torch.exp((level+dec).clamp(-4.5,4.7))
        return (base*norm)*mult

class GPUD:
    def __init__(self,d,device='cuda',upto=None):
        self.d=d; n,t=d.y.shape
        self.device=device
        self.upto=t if upto is None else upto
        def tt(x,typ=None):
            return torch.as_tensor(x,dtype=typ,device=device)
        self.tt=tt
        self.y=tt(np.ascontiguousarray(d.y[:,:self.upto].T))
        self.p=tt(np.ascontiguousarray(d.wprice.T))
        self.sp=F.pad(self.y.cumsum(0), (0,0,1,0))
        self.snz=F.pad((self.y>0).to(torch.float32).cumsum(0), (0,0,1,0))
        self.py=tt(np.maximum.accumulate(d.wprice,axis=1).T.copy())
        self.ids=tt(d.codes,torch.long)
        self.pt=tt(d.week,torch.long)
        self.week=d.week
        self.dow=tt(d.wday,torch.long)
        self.snap=tt(d.snap)
        self.age=tt((d.wprice>0).argmax(1),torch.long)
        self.i=tt(np.arange(n),torch.long)
        self.ix={u:tt(np.arange(u),torch.long) for u in [7,28,56,84,91]}
        ef=np.concatenate([np.roll(d.event,shift,axis=0) for shift in [-3,-2,-1,0,1,2,3]],axis=1)
        cd=d.cal.date.dt
        yd=(cd.dayofyear.values-1)/365.25
        dom=cd.day.values
        dow=np.eye(7,dtype=np.float32)[d.wday]
        cal=np.concatenate([dow,ef,np.stack([np.sin(2*np.pi*yd),np.cos(2*np.pi*yd),np.sin(4*np.pi*yd),np.cos(4*np.pi*yd),dom/31.,np.sin(2*np.pi*(dom-1)/31.),np.cos(2*np.pi*(dom-1)/31.),(dom<=3).astype(float),(dom>=26).astype(float)],axis=-1)],axis=-1).astype(np.float32)
        self.cf=tt(cal)
        self.padsnap=F.pad(self.snap,(3,3))
        self.g=[]
        for lev in [2,7,8,9,10]:
            lo,hi=d.bounds[lev:lev+2]
            gi=tt(d.group[lev],torch.long)
            gmat=d.mat[lo:hi]@d.y[:,:self.upto]
            gg=tt(np.ascontiguousarray(gmat.T))
            cs=F.pad(gg.cumsum(0),(0,0,1,0))
            self.g.append((gi,gg,cs))
    def features(self,t,i,h=28):
        ids=self.ids[i]; n=len(i); only=self.ix[28][:h]
        q=t+only
        y=self.y; p=self.p; s=self.sp
        def avg(w,end=t):
            return (s[end,i]-s[end-w,i])/w
        ms=[avg(k) for k in [3,7,14,28,56,91,182,364]]
        m3,m7,m14,m28,m56,m91,m182,m364=ms
        base=.07+.50*m28+.30*m56+.20*m91
        sc=.12+base
        def tr(x):
            return torch.log1p(x.clamp_min(0)/sc)
        def lgr(a,b):
            return ((a+.2)/(b+.2)).clamp(.05,20).log()
        zz=[(self.snz[t,i]-self.snz[t-k,i])/k for k in [7,28,91,364]]
        pri=p[self.week[t-1],i]
        oldpri=p[self.week[t-1]-8,i]
        mp=self.py[self.week[t-1],i]
        preprice=p[(self.week[t-1]-self.ix[7])[:,None],i]
        age=(self.week[t-1]-self.age[i]).clamp_min(0)
        static=[x for x in [base.log(),m91.log1p(),m364.log1p(),pri.log1p(),lgr(pri,mp),lgr(pri,oldpri),age.float().log1p()/5]+[tr(m) for m in ms]+zz]
        static +=[tr(avg(k,t-k)) for k in [7,14,28,56]]
        for off in [364,728]:
            if t-off>=56:
                b=avg(56,t-off)
                static += [tr(b),tr(avg(28,t-off+28)),lgr(avg(28,t-off+28),b)]
            else:
                static += [torch.zeros_like(base)]*3
        static +=[lgr(x,pri) for x in preprice]
        hx=(y[(t-56+self.ix[56])[:,None],i]/sc).clamp(0,50).log1p().T
        hlast=(y[(t-364-14+self.ix[56])[:,None],i]/sc).clamp(0,50).log1p().T
        hist=torch.cat([hx,hlast],-1)
        fq=p[self.pt[q,None],i]
        bp=p[self.pt[q,None]-1,i]
        np_=p[(self.pt[q,None]+1).clamp_max(p.shape[0]-1),i]
        def ftr(x):
            return torch.log1p((x/sc[None,:]).clamp(0,50))
        f=[fq.log1p(),lgr(fq,pri),lgr(fq,bp),lgr(fq,np_),lgr(fq,mp)]
        f += [self.padsnap[ids[:,4],q[:,None]+j+3] for j in [-3,-2,-1,0,1,2,3]]
        dt=q-(only//7+1)*7
        for nw in [4,13,26]:
            # last seasonal averages relative to the cutoff, with the correct target weekday
            ix=dt[:,None] - 7*torch.arange(nw,device=y.device)[None,:]
            w=y[ix[:,:,None],i[None,None,:]].mean(1)
            f.append(ftr(w))
        for off in [364,728]:
            if t-off>=56:
                fq0=q-off
                f.extend([ftr((s[(fq0+4)[:,None],i]-s[(fq0-3)[:,None],i])/7),
                          ftr((s[(fq0+11)[:,None],i]-s[(fq0-10)[:,None],i])/21),
                          ftr(sum(y[(fq0+j)[:,None],i] for j in [-7,0,7])/3)])
            else:f += [torch.zeros_like(fq)]*3
        for gi,g,gs in self.g:
            ix=gi[i]
            m=(gs[t,ix]-gs[t-56,ix])/56
            ma=(gs[t,ix]-gs[t-14,ix])/14
            mb=(gs[t,ix]-gs[t-182,ix])/182
            gy=(gs[t-364,ix]-gs[t-420,ix])/56
            static.extend([m.log1p(),lgr(ma,m),lgr(m,mb),lgr(m,gy)])
            wd=g[(dt[:,None]-7*self.ix[7][None,:])[:,:,None],ix[None,None,:]].mean(1)
            sn=(gs[(q-364+11)[:,None],ix]-gs[(q-364-10)[:,None],ix])/21
            f.extend([lgr(wd,m),lgr(sn,gy)])
        fu=torch.cat([self.cf[q][None,:,:].expand(n,-1,-1),torch.stack(f,-1).transpose(0,1)],-1)
        mult=(fq.T>0)
        return ids,torch.stack(static,-1),hist,fu,base[:,None],mult
    def build(self,mode='a',width=96):
        sizes=np.max(self.d.codes,axis=0)+1
        i=self.i[:2]
        _,s,h,f,_,_=self.features(max(800,self.upto-1),i,h=1)
        return Net(sizes,s.shape[-1],h.shape[-1],f.shape[-1],width,mode).to(self.device)
    def agsetup(self,cut):
        d=self.d
        ro=np.array(d.bounds[:-1])[:,None]+d.group
        self.groups=self.tt(ro,torch.long)
        m=d.mat
        self.spmat=torch.sparse_csr_tensor(self.tt(m.indptr,torch.int32),self.tt(m.indices,torch.int32),self.tt(m.data),size=m.shape)
        sb=Score(d,cut)
        self.scale=self.tt(sb.scale, torch.float32).clamp_min(.04).sqrt()
        self.coeff=self.tt(sb.coeff,torch.float32)*self.scale
        # Blend actual dollar shares with a mild uniform share to avoid neglecting niche items.
        self.wt=self.coeff

def eval_all(g,m,cut):
    d=g.d;m.eval()
    outs=[]
    with torch.no_grad(),torch.autocast(g.device,torch.bfloat16,enabled=(g.device=='cuda')):
        for i in g.i.split(1024):
            outs.append(m(*g.features(cut,i,d.h)).cpu().numpy())
    return np.concatenate(outs)

def eval_snapshot_blends(g, snapshots, cut):
    """Shared live covariates for all snapshots of the same feature encoder."""
    names=[key for key,mods in snapshots.items() if mods]
    result={k:[] for k in names}
    for key in names:
        for mod in snapshots[key]:mod.eval()
    with torch.inference_mode(),torch.autocast(g.device,torch.bfloat16,enabled=(g.device=='cuda')):
        for i in g.i.split(1024):
            xs=g.features(cut,i,g.d.h)
            for key in names:
                single=[mod(*xs) for mod in snapshots[key]]
                p=torch.stack(single,0).mean(0)
                result[key].append(p.cpu().numpy())
    return {k:np.concatenate(v) for k,v in result.items()}

def save_eval(d,g,m,cut,ev,stem,step,mode,width,always=False):
    vals=[]
    for i in ev:
        pred=eval_all(g,m,i)
        if i+d.h<=d.t:
            vals.append(Score(d,i)(pred))
        np.save(f'/tmp/{stem}_{step}_{i}.npy',pred)
    if always or cut==d.t:
        torch.save(dict(state=m.state_dict(),mode=mode,width=width),f'/work/{stem}{step}.pt' if cut==d.t else f'/tmp/{stem}{step}.pt')
    print('EVAL',stem,step,vals,time.time(),flush=True)

def fit(d,cut,ev,stem,seed=170,steps=4000,batch=768,mode='a',width=96,pretrain=None,lookback=1050,hier=0,ema=0.,multidate=1,losstype="tw"):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    # Only validation inference receives subsequent, already observed histories.
    g=GPUD(d,upto=max([cut]+ev))
    m=g.build(mode,width)
    if pretrain:
        m.load_state_dict(torch.load(pretrain,map_location='cuda')['state'])
    avg=copy.deepcopy(m).eval().requires_grad_(False) if ema else None
    opt=torch.optim.AdamW(m.parameters(),lr=.0018 if not pretrain else .00065,weight_decay=.012,fused=True)
    starts=np.arange(max(800,cut-lookback),cut-27)
    prob=np.exp2((starts-cut)/(470 if mode=='a' else 310)); prob/=prob.sum()
    if hier:
        g.agsetup(cut)
    begin=time.time()
    dscore=Score(d,cut)
    w=torch.as_tensor(dscore.coeff[d.bounds[-2]:]*np.sqrt(dscore.scale[d.bounds[-2]:]),device=g.device,dtype=torch.float32)
    p=(w/w.mean()).clamp(.08,8).sqrt()
    def pointloss(pr,y0,norm,pw):
        z=pr.clamp_min(.0003)/norm; target=y0/norm
        if losstype=='mse':
            return (((z-target).square().clamp_max(25)+.2*(z.pow(.8)/.8+target*z.pow(-.2)/.2))*pw).mean()
        if losstype=='mix':
            return ((.08*(z-target).square().clamp_max(100)+z.pow(.8)/.8+target*z.pow(-.2)/.2)*pw).mean()
        return ( (z.pow(.8)/.8+target*z.pow(-.2)/.2) * pw ).mean()
    for s in range(1,steps+1):
        t=int(rng.choice(starts,p=prob))
        hf=hier and (s%hier==0)
        if hf:
            i=g.i
            # Whole panel for a sparse coherent loss; shorter horizon keeps the largest tensors manageable.
            h=14
        else:
            i=torch.randint(d.n,(batch,),device=g.device)
            h=d.h
        m.train()
        with torch.autocast('cuda',torch.bfloat16):
            if hf:
                from torch.utils.checkpoint import checkpoint
                prl=[]; nml=[]
                for j in i.split(2048):
                    fe=g.features(t,j,h)
                    prl.append(checkpoint(m,*fe,use_reentrant=False))
                    nml.append(fe[-2])
                pr=torch.cat(prl)
                y0=g.y[(t+g.ix[28][:h])[:,None],i].T
                norm=.55+torch.cat(nml)
                loss=pointloss(pr,y0,norm,p[i,None])
            elif multidate>1:
                seq=[(t,j) for j in i.tensor_split(multidate)]
                seq=[(t if a==0 else int(rng.choice(starts,p=prob)),j) for a,(t,j) in enumerate(seq)]
                fl=[g.features(t,j,h) for t,j in seq]
                pr=m(*[torch.cat(xs,0) for xs in zip(*fl)])
                yy=torch.cat([g.y[(t+g.ix[28][:h])[:,None],j].T for t,j in seq])
                loss=pointloss(pr,yy,.55+torch.cat([f[-2] for f in fl]),p[i,None])
            else:
                fe=g.features(t,i,h)
                pr=m(*fe)
                y0=g.y[(t+g.ix[28][:h])[:,None],i].T
                loss=pointloss(pr,y0,.55+fe[-2],p[i,None])
        if hf:
            a=torch.sparse.mm(g.spmat,(pr-y0).contiguous())
            x=a.square().mean(1)/g.scale.square()
            al=((x+.25).sqrt()*g.wt).sum()
            loss=0.50*loss+0.50*al
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),4.)
        for group in opt.param_groups:
            if pretrain:
                group['lr']=.00065*(.50+.50*np.cos(.5*np.pi*s/steps))
            else:
                group['lr']=.0018*min(s/100,1)*(.25+.75*np.cos(.5*np.pi*s/steps))
        opt.step()
        if ema:
            with torch.no_grad():
                torch._foreach_lerp_(list(avg.parameters()),list(m.parameters()),max(1-ema,1/(s+1)))
        if s%250==0: print('step',s,round(loss.item(),4),round(time.time()-begin,2),flush=True)
        if s in {650,1300,2100,3000,4500,6000,steps}:
            save_eval(d,g,avg if ema else m,cut,ev,stem,s,mode,width,True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--lag',type=int,default=84);ap.add_argument('--eval',type=int,nargs='*',default=[84,56,28])
    ap.add_argument('--stem',default='nn');ap.add_argument('--steps',type=int,default=3000)
    ap.add_argument('--seed',type=int,default=170);ap.add_argument('--batch',type=int,default=768)
    ap.add_argument('--mode',default='a');ap.add_argument('--width',type=int,default=96)
    ap.add_argument('--pretrain');ap.add_argument('--hier',type=int,default=0);ap.add_argument('--lookback',type=int,default=1050)
    ap.add_argument('--ema',type=float,default=0.);ap.add_argument('--multidate',type=int,default=1);ap.add_argument('--loss',default='tw')
    a=ap.parse_args()
    d=Data('/task',research=True)
    fit(d,d.t-a.lag,[d.t-l for l in a.eval],a.stem,a.seed,a.steps,a.batch,a.mode,a.width,a.pretrain,a.lookback,a.hier,a.ema,a.multidate,a.loss)
