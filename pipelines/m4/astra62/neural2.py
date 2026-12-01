import torch,math,os,numpy as np,time
from torch import nn
from torch.nn import functional as F
from data import cached
from neural import Data,errors
ROOT=os.path.dirname(os.path.abspath(__file__))
class HData(Data):
    def setup(self,off):
        n=(self.n-off).cpu().numpy()
        # stable cohort vocabulary by prevalence of observed history lengths
        u,counts=np.unique(n,return_counts=True);rank=np.argsort(np.argsort(-counts,kind='stable'),kind='stable')
        c=rank[np.searchsorted(u,n)]
        self.coh=torch.tensor(np.where(counts[np.searchsorted(u,n)]>=6,np.minimum(c,99),99),device=self.device)
        self.obs=self.n-off

def pool(x,k):
    return F.adaptive_avg_pool1d(x[:,None],k)[:,0] if x.shape[1]>k else x
class Res(nn.Module):
    def __init__(self,w,drop):
        super().__init__()
        self.seq=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w*2),nn.SiLU(),nn.Dropout(drop),nn.Linear(w*2,w))
    def forward(self,x):return x+.5*self.seq(x)
class Hybrid(nn.Module):
    def __init__(self,c):
        super().__init__();self.c=c;h,s,L=c['h'],c['s'],c['L'];w=c['width'];self.P=c['periods']
        self.cat=nn.Embedding(6,6);self.coh=nn.Embedding(100,12)
        self.phase=nn.Embedding(max(4,s),6);self.phase2=nn.Embedding(max(4,s),4)
        self.register_buffer('tt',torch.arange(1,h+1).float()[None])
        # Inputs calculated via dry run
        with torch.no_grad():
            t=torch.full((2,),L,dtype=torch.long);z=torch.ones(2,L);one=torch.ones(2);lab=torch.zeros(2,dtype=torch.long)
            inp,anchor,sc,alast=self.process(z,t,lab,one,lab,t)
        self.stem=nn.Sequential(nn.Linear(inp.shape[1],w),nn.LayerNorm(w),nn.SiLU())
        self.body=nn.Sequential(*[Res(w,c['drop']) for i in range(c['nb'])]);self.final=nn.LayerNorm(w)
        self.linear=nn.Linear(w,h+anchor.shape[1]+4)
        nn.init.normal_(self.linear.weight,std=.002);nn.init.zeros_(self.linear.bias)
    def process(self,x,end,cat,sd,coh,n):
        c=self.c;h,s,L=c['h'],c['s'],c['L'];B=x.shape[0]
        log=c.get('log',False);a=x.clamp_min(.01).log() if log else x
        df=a[:,1:]-a[:,:-1];last=a[:,-1:]
        gain=(.5*df[:,-2*h:].abs().mean(1)+.5*df.abs().sum(1)/(end-1).clamp(1,L-1))*min(3.,.7*h**.5)
        sc=(gain+(.002 if log else .002*x[:,-1].abs()+.000001))[:,None]
        z=((a-last)/sc).clamp(-70,70)
        V=[];anchors=[];steps=self.tt
        clear=z
        seas=torch.zeros_like(steps)+z[:,-1:]
        for per in self.P:
            cycles=min(24,L//per)
            # Detrend within each cycle by subtracting a smoothed local trend
            v=clear[:,-cycles*per:].reshape(B,cycles,per)
            levels=v.mean(2)
            if cycles>1:
                slope=(levels[:,1:]-levels[:,:-1]).clamp(-16,16)/per
                slope=.5*(F.pad(slope,(0,1),mode='replicate')+F.pad(slope,(1,0),mode='replicate'))
            else:slope=torch.zeros_like(levels)
            detr=v-levels[:,:,None]-slope[:,:,None]*(torch.arange(per,device=x.device)[None,None,:]-(per-1)*.5)
            ages=torch.arange(cycles-1,-1,-1,device=x.device)[None,:]
            mask=((end[:,None]/per-ages).clamp(0,1))
            pp=[]
            for decay in [2.0,9.0]:
                wt=(.5**(ages/decay))*mask
                pat=(detr*wt[:,:,None]).sum(1)/(wt.sum(1,keepdim=True)+.4)
                pp.append(pat)
                V+=[pool(pat,min(30,per))]
            pat=.45*pp[0]+.55*pp[1]
            back=pat.repeat(1,(L+per-1)//per)[:,-L:]
            fc=pat.repeat(1,(h+per-1)//per)[:,:h]
            clear=clear-back;seas=seas+fc
            V+=[(detr-pat[:,None]).abs().mean((1,2))[:,None],pool(detr[:,-1],min(per,24))]
        def ave(v,k):return v[:,-min(k,L):].mean(1,keepdim=True)
        level=.45*clear[:,-1:]+.35*ave(clear,3)+.20*ave(clear,min(6,h))
        xm=torch.arange(-L+1,1,device=x.device).float()
        anchors+=[torch.zeros_like(level+steps),seas+clear[:,-1:],level+seas,seas+ave(clear,max(h//2,s))]
        starts=[max(4,h//2),h+1,2*h,4*h,L]
        for k in starts:
            k=min(k,L);v=clear[:,-k:];tm=xm[-k:];mask=(end[:,None]+tm>0).float();wt=mask.sum(1,keepdim=True).clamp_min(1)
            mt=(tm*mask).sum(1,keepdim=True)/wt;mv=(v*mask).sum(1,keepdim=True)/wt
            slope=((v-mv)*(tm-mt)*mask).sum(1,keepdim=True)/(((tm-mt)**2*mask).sum(1,keepdim=True)+1.)
            # extrapolation from local average vs from last level, providing candidate anchors
            anchors.extend([seas+level+slope*steps,seas+mv+(steps-mt)*slope])
            V.extend([slope*4,mv,((v-mv)**2*mask).sum(1,keepdim=True).div(wt).clamp_min(0).sqrt(),((v-mv-slope*(tm-mt)).abs()*mask).sum(1,keepdim=True)/wt])
        anchors.append(ave(z,3)+.0*steps)
        A=torch.stack(anchors,1)
        compL=min(L,max(h*4,48))
        # companding prevents huge trends from swamping small adjustments
        compress=lambda x:torch.asinh(x)
        shape=[pool(z,min(96,L)),z[:,-min(2*h,L):],pool(torch.diff(z),min(48,L-1)),pool(clear,min(80,L)),clear[:,-min(h,L):]]
        for k in (4,12,36):
            dz=torch.diff(z[:,-min(L,k+1):]); V.extend([(dz>0).float().mean(1,keepdim=True),(dz==0).float().mean(1,keepdim=True),dz.abs().mean(1,keepdim=True)])
        lev=x[:,-1].clamp_min(.0001);meta=torch.stack([end.float().log()/3-1,n.float().log()/3-1,lev.log()/3-2.3,(sd/lev+.0001).log()/3+1,(end/n.clamp_min(1)),(sc[:,0]/(torch.ones_like(lev) if log else lev)).clamp_min(1e-7).log()*.3+1, (torch.diff(x[:,-min(24,L):])==0).float().mean(1),(x[:,-min(h,L):]-x[:,-min(h,L):].round()).abs().mean(1)],1)
        emb=torch.cat([self.cat(cat),self.coh(coh),self.phase(end%self.phase.num_embeddings),self.phase2((end-n)%self.phase.num_embeddings)],1)
        return torch.cat([compress(torch.cat(shape+V,1)),meta,emb],1),A.clamp(-30,30),sc,last
    def forward(self,x,end,cat,sd,coh,n):
        z,A,sc,last=self.process(x,end,cat,sd,coh,n)
        h=self.c['h'];u=self.final(self.body(self.stem(z)));o=self.linear(u);na=A.shape[1]
        a=(A*o[:,h:h+na,None].softmax(1)).sum(1)
        t=self.tt/h
        f=a+o[:,:h]+o[:,-4:-3]+o[:,-3:-2]*t+o[:,-2:-1]*t.square()+o[:,-1:]*t.sqrt()
        p=f.float()*sc+last
        return p.clamp(-8,18).exp() if self.c.get('log') else p

@torch.no_grad()
def predict2(net,d,off=0,metric=False):
    net.eval();p=[];vals=[]
    for ii in torch.arange(d.N,device=d.device).split(512):
        x,e,c,scale,y=d.window(ii,d.n[ii]-off,net.c['L'],off>0)
        pr=net(x,e,c,scale,d.coh[ii],d.obs[ii]);p.append(pr.cpu().numpy())
        if metric:vals.append(torch.stack(errors(pr,y,scale),1).cpu().numpy())
    if metric:
        v=np.concatenate(vals);return np.concatenate(p),np.mean(v[np.isfinite(v).all(1)],0)
    return np.concatenate(p)
CFG={'YEARLY':(54,192,[]),'MONTHLY':(240,288,[12]),'QUARTERLY':(112,224,[4]),'DAILY':(112,160,[7,5]),'HOURLY':(672,256,[24,168]),'WEEKLY':(208,192,[52])}
def train(g,var,iters,full,seed):
    import copy
    torch.set_num_threads(1);torch.manual_seed(seed);torch.set_float32_matmul_precision('high')
    d=HData(cached(g));h,s=d.h,d.s;off=0 if full else h;d.setup(off)
    L,w,P=CFG[g]
    c=dict(L=L,width=w,periods=P,nb=3,drop=.12,h=h,s=s,log=var.startswith('log'),var=var)
    if var.endswith('sm'):c.update(width=128,nb=2,drop=.18)
    net=Hybrid(c).cuda();ema=copy.deepcopy(net);ep=list(ema.parameters());pp=list(net.parameters());opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.012,fused=True)
    em=d.obs;minp=min(5,h)
    elig=torch.where(em>=minp+1)[0];best=1e15
    for it in range(1,iters+1):
        net.train();B=512
        idx=elig[torch.randint(len(elig),(B,),device='cuda')];obs=em[idx]
        u=torch.rand(B,device='cuda');v=torch.rand_like(u)
        # mixture of full and partially-observed forecast windows, no horizon targets after cutoff
        hh=torch.where(v<.25,torch.randint(1,h+1,(B,),device='cuda'),h).minimum(obs-minp)
        back=(obs-hh-minp).clamp_min(0)
        back=torch.where(torch.rand_like(u)<.5,back.clamp(max=max(3*h,20)),back)
        e=obs-hh-(u*(back+1)).long()
        x,e,cat,scale,_=d.window(idx,e,L,False)
        ytpos=e[:,None]+torch.arange(h,device='cuda');mask=(ytpos<obs[:,None]);y=d.y[d.start[idx,None]+ytpos.minimum(obs[:,None]-1)]
        coh=d.coh[idx];n=obs
        # reduce reliance on exact cohorts and static lengths
        drop=torch.rand(B,device='cuda')<.12
        coh=torch.where(drop,99,coh)
        if var.endswith('aug') or var=='log' or var=='base':
            # local scale/level augmentation independent of forecast values
            scalea=(.55*torch.randn(B,1,device='cuda')).exp()
            shift=x[:,-1:]*(torch.rand(B,1,device='cuda')-.45)*.25
            shift=torch.maximum(shift,-.8*x.min(1,keepdim=True)[0])
            x=(x+shift)*scalea;y=(y+shift)*scalea;scale=scale*scalea[:,0]
        pred=net(x,e,cat,scale,coh,n)
        err=(pred-y).abs()
        sl=scale+.001*abs(x[:,-1])+1e-6
        sm=(2*err/(pred.abs()+y.abs()).clamp_min(.0001))/.14;ma=err/sl[:,None]/1.9
        loss=(((sm+ma)*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
        frac=it/iters
        lr=(.00008+(.0008-.00008)*.5*(1+math.cos(math.pi*frac)))*min(1.,it/80)
        for gr in opt.param_groups:gr['lr']=lr
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(pp,2.);opt.step()
        with torch.no_grad():torch._foreach_lerp_(ep,pp,max(.008,1/(it+1)))
        if it%500==0 or it==iters:
            if off:
                p,v=predict2(ema,d,off,True);sco=v[0]/14+v[1]/1.9;print(g,var,it,v,flush=True)
            else:sco=-it
            if sco<best:
                best=sco;tag=f'{g}_hyb_{var}_{seed}'+('_full' if full else '')
                torch.save((c,ema.state_dict()),ROOT+'/models/'+tag+'.pt')
                if off:np.save('/tmp/research/'+tag+'.npy',p)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--groups',nargs='+',default=list(CFG));ap.add_argument('--var',default='log');ap.add_argument('--iters',type=int,default=3500);ap.add_argument('--seed',type=int,default=101);ap.add_argument('--full',action='store_true');a=ap.parse_args()
 for g in a.groups:train(g,a.var,a.iters,a.full,a.seed)
