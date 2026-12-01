"""Patch encoders and amortized local autoregression over historical examples of the same series."""
import numpy as np,torch,math,os,copy
from torch import nn
from torch.nn import functional as F
from neural import Data,errors
from data import cached
ROOT=os.path.dirname(os.path.abspath(__file__))
CFG={'YEARLY':(12,50,2,1,112),'QUARTERLY':(24,116,4,2,144),'MONTHLY':(48,264,12,4,160),'WEEKLY':(40,288,8,6,96),'DAILY':(28,168,7,3,96),'HOURLY':(72,720,24,8,144)}
class Dense(nn.Module):
 def __init__(self,a,b,w,p=0.):super().__init__();self.m=nn.Sequential(nn.Linear(a,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(p),nn.Linear(w,b))
 def forward(self,x):return self.m(x)
class Patch(nn.Module):
 def __init__(self,c):
    super().__init__();self.c=c;W,T,P,stride,width=c['W'],c['L'],c['P'],c['stride'],c['w'];h,s=c['h'],c['s']
    D=32;self.cat=nn.Embedding(6,5)
    self.encoder=Dense(W+12+5,D+12,width,.04);self.gforecast=Dense(D+12,h+2,width,.09)
    # Encode support descriptions, relative errors of the global model, and learned similarities
    self.value=Dense(D+h*2,56,96);self.cond=Dense(D+12+112+3*h+15,width,width,.11)
    self.out=nn.Sequential(nn.Linear(width,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.08),nn.Linear(width,2*h+4))
    self.temp=nn.Parameter(torch.tensor(1.));self.ridge=nn.Parameter(torch.tensor(.0))
    self.register_buffer('t',torch.arange(1,h+1).float()/h)
    self.register_buffer('pos',torch.arange(-W,0))
 def forward(self,x,end,cat,sd,extra=False):
    c=self.c;L,W,st,h,s=c['L'],c['W'],c['stride'],c['h'],c['s'];B=x.shape[0]
    # Last support is completed at the query time. Recent and distant examples of length W.
    ei=torch.arange(L-h,0,-st,device=x.device).flip(0)
    ei=torch.cat([ei,ei.new_tensor([L])]);K=len(ei)-1
    e=(end[:,None]+ei[None]-L)
    past=x[:,(ei[:,None]+self.pos[None]).clamp_min(0)] # B,K+1,W
    dx=torch.diff(past);last=past[:,:,-1:]
    log=c.get('log',False);a=past.clamp_min(.01).log() if log else past;d=torch.diff(a);l=a[:,:,-1:]
    se=(d.abs().sum(2)/(e-1).clamp(1,W-1)*min(2.5,h**.5)+(.002 if log else last[:,:,0].abs()*.002+.001))[:,:,None]
    z=((a-l)/se).clamp(-50,50);lv=z[:,:,-min(h,W):].mean(2)
    m=d.abs().mean(2)
    meta=torch.stack([lv,z.std(2,unbiased=False),z[:,:,-3:].mean(2),z[:,:,-min(h*2,W):].mean(2), (d>0).float().mean(2),(d==0).float().mean(2),d[:,:,-3:].mean(2)/se[:,:,0],d.mean(2)/se[:,:,0],
        (se[:,:,0]/(1 if log else last[:,:,0].abs()+.01)).clamp_min(1e-7).log()*.35,(last[:,:,0].abs()+1).log()*.30-2.3,dx.abs().mean(2)/(sd[:,None]+.005*last[:,:,0].abs()+.001),(e/W).clamp(0,1)],2)
    inp=torch.cat([torch.asinh(z),torch.asinh(meta),self.cat(cat)[:,None].expand(-1,len(ei),-1)],2)
    enc=self.encoder(inp);key=F.normalize(enc[:,:,:32],dim=2)
    g0=self.gforecast(enc);base=g0[:,:,:h]+g0[:,:,h:h+1]+g0[:,:,-1:]*self.t
    # Analytical level and seasonal anchors
    if s>1 and W>=s:
        sea=z[:,:,-s:]-z[:,:,-s:].mean(2,keepdim=True)
        if W>=2*s:sea=.5*sea+.5*(z[:,:,-2*s:-s]-z[:,:,-2*s:-s].mean(2,keepdim=True))
        base=base+.6*sea.repeat(1,1,(h+s-1)//s)[:,:,:h]+.5*z[:,:,-s:].mean(2,keepdim=True)
    k=max(2,min(W,h)//2);old=z[:,:,-min(W,h*2):-h].mean(2) if W>h else z[:,:,:k].mean(2)
    base=base+.32*(z[:,:,-k:].mean(2)-old)[:,:,None]*self.t
    # Support observed futures transformed to their own local scales
    truth=x[:,ei[:-1,None]+torch.arange(h,device=x.device)[None]]
    if log:truth=truth.clamp_min(.01).log()
    yy=((truth-l[:,:-1])/se[:,:-1]).clamp(-30,30);res=(yy-base[:,:-1]).clamp(-20,20)
    valid=e[:,:-1]>=min(5,W)
    # content and recency weighted supports; retain well-defined all-masked case
    sim=(key[:,:-1]*key[:,-1:]).sum(2)
    age=(L-ei[:-1])/max(L/3,10)
    sw=((self.temp.exp().clamp(1.,12.)*sim-.36*age).masked_fill(~valid,-80)).softmax(1)*valid
    uni=valid.float()/valid.sum(1,keepdim=True).clamp_min(1)
    value=self.value(torch.cat([enc[:,:-1,:32],torch.asinh(yy),torch.asinh(res)],2))
    agg=(value*sw[:,:,None]).sum(1);un=(value*uni[:,:,None]).sum(1)
    avg=(res*sw[:,:,None]).sum(1);avgy=(yy*sw[:,:,None]).sum(1)
    # differentiable kernel-ridge update, regularized to shared prior
    des=torch.cat([torch.ones_like(sim[:,:,None]),torch.tanh(enc[:,:-1,-12:])],2)
    desq=torch.cat([torch.ones_like(sim[:,:1]),torch.tanh(enc[:,-1,-12:])],1)
    weight=(.3*uni+.7*sw)*valid.sum(1,keepdim=True).clamp(max=32)
    X=des.transpose(1,2)*weight[:,None,:]
    prec=X@des+torch.eye(13,device=x.device)[None]*self.ridge.exp().clamp(.15,10)*2
    rhs=X@res
    loc=(desq[:,None]@torch.linalg.solve(prec,rhs)).squeeze(1)
    aux=torch.cat([meta[:,-1],end.float().log()[:,None]/4,(end/L).clamp(max=1)[:,None],valid.float().mean(1,keepdim=True)],1)
    inp2=torch.cat([enc[:,-1],agg,un,torch.asinh(avg),torch.asinh(loc),torch.asinh(avgy),aux],1)
    v=self.out(self.cond(inp2))
    f=base[:,-1]+v[:,:h]+v[:,h:h+1]+v[:,h+1:h+2]*self.t + v[:,-2:-1].sigmoid()*loc + .4*v[:,-1:].sigmoid()*avg
    p=f*se[:,-1]+l[:,-1];prior=base[:,-1]*se[:,-1]+l[:,-1]
    if log:p=p.clamp(-9,18).exp();prior=prior.clamp(-9,18).exp()
    return (p,prior) if extra else p
@torch.no_grad()
def patchpredict(net,d,off=0,metric=False):
 net.eval();p=[];vals=[]
 for ii in torch.arange(d.N,device=d.device).split(256):
    x,e,c,sd,y=d.window(ii,d.n[ii]-off,net.c['L'],off>0)
    pr=net(x,e,c,sd);p.append(pr.cpu().numpy())
    if metric:vals.append(torch.stack(errors(pr,y,sd),1).cpu().numpy())
 if metric:
    v=np.concatenate(vals);return np.concatenate(p),v[np.isfinite(v).all(1)].mean(0)
 return np.concatenate(p)
def train(g,var,iters,full,seed):
 torch.set_num_threads(1);torch.manual_seed(seed);torch.set_float32_matmul_precision('high')
 d=Data(cached(g));h,s=d.h,d.s;off=0 if full else h;W,L,P,st,w=CFG[g]
 c=dict(h=h,s=s,W=W,L=L,P=P,stride=st,w=w,log=var.startswith('log'))
 net=Patch(c).cuda();ema=copy.deepcopy(net);pp=list(net.parameters());ep=list(ema.parameters());opt=torch.optim.AdamW(pp,lr=.001,weight_decay=.008,fused=True);best=1e10
 em=d.n-off;eligible=torch.where(em>4)[0]
 for it in range(1,iters+1):
    B=256;net.train();idx=eligible[torch.randint(len(eligible),(B,),device='cuda')];n=em[idx]
    hh=torch.where(torch.rand(B,device='cuda')<.18,torch.randint(1,h+1,(B,),device='cuda'),h).minimum(n-4)
    back=n-hh-4;back=torch.where(torch.rand(B,device='cuda')<.5,back.clamp(max=4*h),back)
    e=n-hh-(torch.rand(B,device='cuda')*(back+1)).long()
    x,e,cat,sc,_=d.window(idx,e,L,False);pos=e[:,None]+torch.arange(h,device='cuda');mask=pos<n[:,None]
    y=d.y[d.start[idx,None]+pos.minimum(n[:,None]-1)]
    # shift and common rescaling of observation levels
    shift=torch.randn(B,1,device='cuda')*.16*x[:,-1:];shift=shift.maximum(-.85*x.min(1,keepdim=True)[0]);a=(.28*torch.randn(B,1,device='cuda')).exp()
    x=(x+shift)*a;y=(y+shift)*a;sc=sc*a[:,0]
    pr,prior=net(x,e,cat,sc,True)
    def loss(p):
        err=(p-y).abs();ms=(2*err/(p.abs()+y.abs()).clamp_min(.001))/.14+err/(sc+.0015*x[:,-1].abs()+.001)[:,None]/1.9
        return ((ms*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()
    lossval=loss(pr)+.15*loss(prior);opt.zero_grad(set_to_none=True);lossval.backward();torch.nn.utils.clip_grad_norm_(pp,1.5);opt.step()
    for par in opt.param_groups:par['lr']=min(1.,it/70)*(.00008+.00085*(1+math.cos(math.pi*it/iters))/2)
    with torch.no_grad():torch._foreach_lerp_(ep,pp,max(.009,1/(it+1)))
    if it%500==0 or it==iters:
        if off:
            p,v=patchpredict(ema,d,off,True);sco=v[0]/14+v[1]/1.9;print(g,var,it,v,flush=True)
        else:sco=-it
        if sco<best:
            best=sco;tag=f'{g}_patch_{var}_{seed}'+('_full' if full else '');torch.save((c,ema.state_dict()),ROOT+'/models/'+tag+'.pt')
            if off:np.save('/tmp/research/'+tag+'.npy',p)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--groups',nargs='+',default=list(CFG));ap.add_argument('--var',default='raw');ap.add_argument('--iters',type=int,default=3000);ap.add_argument('--seed',type=int,default=85);ap.add_argument('--full',action='store_true');a=ap.parse_args()
 for g in a.groups:train(g,a.var,a.iters,a.full,a.seed)
