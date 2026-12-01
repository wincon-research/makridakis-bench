import argparse,time,copy
import numpy as np
import torch
from torch import nn
from neural import block
from aggregate import AggFeatures
from data import Data,Score

class TopNet(nn.Module):
    def __init__(self,n,quant,cats,ncat,width=88):
        super().__init__()
        self.quant=quant;self.cats=cats
        self.ids=nn.Embedding(n,20)
        self.emb=nn.Embedding(ncat,7)
        self.fx=nn.Sequential(block(len(quant)+7*len(cats),width,.07),nn.Linear(width,48),nn.SiLU())
        self.hist=nn.Sequential(block(84+20,width,.10),block(width,width,.10),nn.Linear(width,64),nn.SiLU())
        self.log_level=nn.Sequential(nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        self.daily=nn.Sequential(nn.Linear(112,96),nn.SiLU(),nn.Dropout(.095),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
        self.smooth=nn.Linear(64,4)
    def forward(self,x,hist,ix):
        cat=self.emb(x[:,:,:,self.cats].long()).flatten(3)
        feat=self.fx(torch.cat([cat,x[:,:,:,self.quant]],-1))
        h=self.hist(torch.cat([hist,self.ids(ix)[None,:,:].expand(x.shape[0],-1,-1)],-1))
        dec=self.daily(torch.cat([feat,h[:,:,None,:].expand(-1,-1,x.shape[2],-1)],-1)).squeeze(-1)
        out=dec.float()+self.log_level(h).float()
        if x.shape[2]==28:
            out=out+.24*self.smooth(h.float()).repeat_interleave(7,dim=-1).float()
        return torch.exp(out.clamp(-3.7,1.6))

class TopContext:
    def __init__(self,d,cut,upto,device='cuda'):
        self.d=d;self.cut=cut;self.device=device
        self.ff=AggFeatures(d,upto,share_cut=cut)
        self.n=self.ff.n
        self.row=torch.arange(self.n,device=device)
        self.y=torch.as_tensor(self.ff.y.astype(np.float32),device=device)
        self.tg=torch.arange(d.h,device=device)
        self.htm=torch.arange(-84,0,device=device)
        self.qs=np.arange(max(cut-1150,620),cut-27)
        x,b=self.ff.get(self.qs[:2],self.qs[:2],variant=1)
        self.cats=[self.ff.names.index(k) for k in self.ff.cat if k not in ['row','key0','key1','key2','key3','key4','key5']]
        self.quant=[j for j,name in enumerate(self.ff.names) if name not in self.ff.cat]
        self.ncat=1+len(d.event_keys)
    def store(self):
        d=self.d
        qs=self.qs
        self.arr=torch.empty((len(qs),self.n,d.h,len(self.ff.names)),device=self.device,dtype=torch.float16)
        for h in range(d.h):
            X,bs=self.ff.get(qs,qs+h,variant=1)
            self.arr[:,:,h]=torch.as_tensor(X.transpose(1,0,2),device=self.device,dtype=torch.float16)
        self.base=torch.as_tensor(bs.T.copy(),device=self.device)
        dates=torch.as_tensor(qs,device=self.device)
        self.hist=(self.y[:,dates[:,None]+self.htm[None,:]].permute(1,0,2)/self.base[:,:,None]).clamp(0,4)
        self.truth=(self.y[:,dates[:,None]+self.tg[None,:]].permute(1,0,2)/self.base[:,:,None]).clamp(0,4)
    def build(self,width):
        return TopNet(self.n,self.quant,self.cats,self.ncat,width).to(self.device)
    def predict(self,m,c):
        q=c+np.arange(self.d.h)
        T,Q=np.full(len(q),c),q
        x,b=self.ff.get(T,Q,variant=1)
        b=b[:,0].copy()
        bx=torch.as_tensor(x,device=self.device,dtype=torch.float32)[None,...]
        hv=self.y[:,c+self.htm]/torch.as_tensor(b,device=self.device)[:,None]
        m.eval()
        with torch.no_grad(),torch.autocast(self.device,torch.bfloat16,enabled=self.device=='cuda'):
            res=m(bx,hv.clamp(0,4)[None,:,:],self.row)[0].cpu().numpy()
        return b[:,None]*res

def train(d,cut,valid,stem='topNN',step=2400,width=88,seed=38,bs=6):
    ctx=TopContext(d,cut,max([cut]+valid))
    ctx.store()
    torch.manual_seed(seed); rng=np.random.default_rng(seed)
    m=ctx.build(width)
    shadow=copy.deepcopy(m).requires_grad_(False)
    opt=torch.optim.AdamW(m.parameters(),lr=.0017,weight_decay=.025,fused=True)
    qq=ctx.qs
    prob=np.exp2((qq-cut)/510);prob/=prob.sum()
    cert=Score(d,cut)
    w=torch.as_tensor(cert.coeff[:ctx.n],device=ctx.device,dtype=torch.float32)
    typ=torch.as_tensor(ctx.ff.node[:,0],device=ctx.device)
    t0=time.time()
    valsc={c:Score(d,c) for c in valid if c+d.h<=d.t}
    for i in range(1,step+1):
        sample=rng.choice(len(qq),bs,p=prob)
        j=torch.as_tensor(sample,device=ctx.device)
        x=ctx.arr[j].float()
        b=ctx.base[j]
        history=ctx.hist[j]
        y=ctx.truth[j]
        m.train()
        with torch.autocast('cuda',torch.bfloat16):
            p=m(x,history,ctx.row)
        e=(p-y)
        # Relative scale weighted to preserve both total-volume accuracy and the store/department view.
        wt=(w[None,:]*b).clamp(.00005,.70)
        wt=wt/(wt.mean()+1e-5)
        rms=(e.square().mean(-1)+.0064).sqrt()
        week=(e.reshape(bs,ctx.n,4,7).mean(-1).square().mean(-1)+.004).sqrt()
        l=(.65*rms+.28*e.square().mean(-1)+.22*week)*wt
        loss=l.mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        for pg in opt.param_groups:pg['lr']=.0017*min(1,i/100)*(.25+.75*np.cos(.5*np.pi*i/step))
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(shadow.parameters()),list(m.parameters()),max(.009,1/(i+1)))
        if i%200==0:print(stem,i,round(float(loss),4),round(time.time()-t0,2),flush=True)
        if i in [550,1100,1700,step]:
            for c in valid:
                p=ctx.predict(shadow,c)
                np.save(f'/tmp/{stem}_{i}_{c}.npy',p)
                if c in valsc:
                    sc=valsc[c]
                    ss=float((np.sqrt(((p-sc.actual[:len(p)])**2).mean(1))*sc.coeff[:len(p)]).sum())
                    print('EVAL',stem,i,c,ss,flush=True)
            if cut==d.t:torch.save(dict(state=shadow.state_dict(),width=width),f'/work/{stem}{i}.pt')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--lag',type=int,default=84);ap.add_argument('--eval',type=int,nargs='*',default=[84,56,28])
    ap.add_argument('--steps',type=int,default=2200);ap.add_argument('--width',type=int,default=88);ap.add_argument('--bs',type=int,default=5)
    ap.add_argument('--stem',default='topNN');ap.add_argument('--seed',type=int,default=38)
    a=ap.parse_args()
    d=Data('/task',True)
    train(d,d.t-a.lag,[d.t-j for j in a.eval],a.stem,a.steps,a.width,a.seed,a.bs)
