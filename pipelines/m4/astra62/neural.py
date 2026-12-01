import torch,math,os,numpy as np
from torch import nn
from torch.nn import functional as F
from data import cached
ROOT=os.path.dirname(os.path.abspath(__file__))
# context generator uses only values strictly before forecast cutoff
class Data:
    def __init__(self,d,device='cuda'):
        self.device=device
        self.y=torch.as_tensor(d['y'],device=device)
        self.n=torch.as_tensor(d['lens'],device=device)
        self.start=self.n.cumsum(0)-self.n
        self.cat=torch.as_tensor(d['cats'],device=device)
        self.h=int(d['h']);self.s=int(d['s']);self.N=len(self.n)
        # season-lag scale cumulative sum, resets algebraically at each boundary
        diff=(self.y-self.y.roll(self.s)).abs().double()
        self.ds=F.pad(diff.cumsum(0),(1,0))
    def window(self,idx,end,L,truth=True):
        st=self.start[idx];ts=end[:,None]+torch.arange(-L,0,device=self.device)
        x=self.y[st[:,None]+ts.clamp_min(0)]
        yt=self.y[(st+end)[:,None]+torch.arange(self.h,device=self.device)] if truth else None
        scale=((self.ds[st+end]-self.ds[st+torch.minimum(end,torch.full_like(end,self.s))])/(end-self.s).clamp_min(1)).float()
        return x, end, self.cat[idx], scale, yt

class Block(nn.Module):
    def __init__(self,ni,L,h,w,depth,p):
        super().__init__()
        layers=[]
        for i in range(depth):
            layers.extend([nn.Linear(ni if i==0 else w,w),nn.ReLU()])
            if p>0:layers.append(nn.Dropout(p))
        self.m=nn.Sequential(*layers);self.out=nn.Linear(w,h+L)
        nn.init.normal_(self.out.weight,std=.003);nn.init.zeros_(self.out.bias)
    def forward(self,x):return self.out(self.m(x))

class Model(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c; L,h,s=c['L'],c['h'],c['s']
        w=c.get('width',256);nb=c.get('nb',4)
        self.cat=nn.Embedding(6,8)
        self.blocks=nn.ModuleList([Block(L+8+9+8,L if i<nb-1 else 0,h,w,c.get('depth',2),c.get('drop',0.)) for i in range(nb)])
        self.register_buffer('ar',torch.arange(1,h+1).float())
    def forward(self,x,end,cat,scale):
        c=self.c;h,s,L=c['h'],c['s'],c['L']
        last=x[:,-1:]; logs=c.get('log',False)
        a=(x.clamp_min(.01).log() if logs else x);last_a=a[:,-1:]
        # mix local and broader scale, bounded below at near-constant windows
        k=min(L,max(4,h))
        dif=(a[:,1:]-a[:,:-1]).abs()
        v1=dif[:,-k:].mean(1,keepdim=True)
        v2=(dif.sum(1)/(end-1).clamp(1,L-1))[:,None]
        sc=(.5*v1+.5*v2)*min(3.,h**.5)+(.003 if logs else last.abs()*.003+.00001)
        z=((a-last_a)/sc).clamp(-40,40)
        def avg(k):return z[:,-min(k,L):].mean(1)
        t=torch.log1p
        meta=torch.stack([end.float().log()/4-1, last[:,0].clamp_min(.01).log()/3-2.5,torch.log((scale+.0001)/(last[:,0].abs()+.01)).clamp(-12,3)*.25,(z[:,1:]-z[:,:-1]).abs().mean(1),avg(2),avg(4),avg(h),avg(2*h),avg(L)],1)
        stats=[]
        for m in [2,4,max(6,h//2),h]:
            m=min(m,L//2)
            stats.extend([z[:,-m:].std(1,unbiased=False),z[:,-2*m:-m].mean(1)-avg(m)])
        feat=torch.cat([self.cat(cat),meta,torch.stack(stats,1).clamp(-10,10)],1)
        slope=(z[:,-min(3,L):].mean(1)-z[:,-min(L,2*h):-min(L-1,h)].mean(1))/(h*1.5)
        pred=.45*slope.clamp(-2,2)[:,None]*self.ar[None,:]
        if s>1 and L>=2*s:
            sea=(z[:,-s:]-avg(s)[:,None])*.55+(z[:,-2*s:-s]-z[:,-2*s:-s].mean(1,keepdim=True))*.45
            pred=pred+.55*sea.repeat(1,(h+s-1)//s)[:,:h]+avg(s)[:,None]*.5
        for b in self.blocks:
            v=b(torch.cat([z,feat],1))
            pred=pred+v[:,:h]
            if v.shape[1]>h:z=z-v[:,h:]
        pred=pred.float()*sc+last_a
        return (pred.clamp(-7,18).exp() if logs else pred)
def errors(pr,yt,scale):
    e=(pr-yt).abs()
    sm=(e/(pr.abs()+yt.abs()).clamp_min(1e-7)).mean(1)*200
    ma=e.mean(1)/scale
    return sm,ma
@torch.no_grad()
def predict(net,data,off=0,ret_metrics=False):
    net.eval();l=[];vals=[]
    for idx in torch.arange(data.N,device=data.device).split(512):
        x,e,c,sc,y=data.window(idx,data.n[idx]-off,net.c['L'],off>0)
        p=net(x,e,c,sc);l.append(p.cpu().numpy())
        if ret_metrics:vals.append(torch.stack(errors(p,y,sc),1).cpu().numpy())
    if ret_metrics:
        val=np.concatenate(vals);mask=(np.isfinite(val).all(1));return np.concatenate(l),np.mean(val[mask],axis=0)
    return np.concatenate(l)
def score(v):return .5*(v[0]/14+v[1]/1.9)
cfgs={'YEARLY':(30,192),'QUARTERLY':(48,256),'MONTHLY':(96,320),'WEEKLY':(120,192),'DAILY':(84,192),'HOURLY':(336,256)}
def train(group,var,iters,off,seed=123,restart=0):
    torch.manual_seed(seed);np.random.seed(seed);torch.set_float32_matmul_precision('high');torch.set_num_threads(1)
    d=Data(cached(group));h=d.h;s=d.s
    L,w=cfgs[group];c=dict(L=L,h=h,s=s,width=w,nb=4,depth=2,drop=.03,log=False)
    if var in ('log','log2'):c.update(log=True,L=max(2*h,L if var=='log' else L//2),drop=.06)
    if var=='long':c.update(L=L*2,nb=5,drop=.08)
    if var=='short':c.update(L=max(h*2,L//2),nb=3,drop=.08)
    net=Model(c).cuda(); opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001,fused=True)
    best=1e9; minpast=max(3,min(h,8)); N=d.N
    # high precision for 1st diff scales, TF32 for linear layers
    endmax=d.n-off-h
    eligible=torch.where(endmax>=minpast)[0]
    for it in range(1,iters+1):
        net.train(); batch=512
        idx=eligible[torch.randint(len(eligible),(batch,),device='cuda')];em=endmax[idx]
        u=torch.rand(batch,device='cuda'); r=torch.rand(batch,device='cuda')
        # draw endpoints from both the full and recent history.
        maxback=torch.where(r<.5,(em-minpast).clamp(max=max(4*h,24)),em-minpast)
        e=em-(u*(maxback+1)).long()
        x,e,cat,sc,y=d.window(idx,e,c['L'])
        pred=net(x,e,cat,sc);err=(pred-y).abs()
        # floor training scales for stability on near-constant prefixes
        ma=err.mean(1)/(sc+(.001*last if False else .0015*x[:,-1].abs())+.0001)
        sm=(2*err/(pred.abs()+y.abs()).clamp_min(1e-4)).mean(1)
        loss=(sm/.14+.5*2*ma/1.9).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if it in [int(iters*.60),int(iters*.85)]:
            for g in opt.param_groups:g['lr']*=.4
        if it%500==0 or it==iters:
            if off:
                pr,v=predict(net,d,off,True);sco=score(v)
                print(group,var,it,np.round(v,4),round(float(sco),4),flush=True)
            else:sco=-it
            if sco<best:
                best=sco
                tag=f'{group}_{var}_{seed}'+('_full' if not off else '')
                torch.save((c,net.state_dict()),ROOT+'/models/'+tag+'.pt')
                if off:np.save('/tmp/research/'+tag+'.npy',pr)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--groups',nargs='+',default=list(cfgs));ap.add_argument('--var',default='base');ap.add_argument('--iters',type=int,default=3000);ap.add_argument('--full',action='store_true');ap.add_argument('--seed',type=int,default=123);a=ap.parse_args()
    for g in a.groups:train(g,a.var,a.iters,0 if a.full else int(cached(g)['h']),a.seed)
