import argparse
import numpy as np
import torch
from torch import nn
from validate import H,datesplits,base_probability,vol,report_prob

def select(d,mode):
    names=d['names']
    keep=np.ones(len(names),bool)
    if mode=='rank':
        keep=np.array([x.endswith('_q') and not x.startswith(('asc','skew','ac','life')) for x in names])
    if mode=='vol':
        keep=np.array([x.startswith(('sd','rsd','b_orth_sd','beta','skew','ac','down','ev','erv','con','pdisp','vr','mstd','mvr')) for x in names])
    if mode=='short':
        keep=np.array([x.endswith('_q') or x.startswith(('mstd','mvr','market','div')) for x in names])
    return np.flatnonzero(keep).tolist()
class Model(nn.Module):
    def __init__(self,n,width=48):
        super().__init__()
        self.embed=nn.Sequential(nn.Linear(n,width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(.18))
        self.mix=nn.Sequential(nn.Linear(width*2,width),nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.18),nn.Linear(width,4))
        self.lin=nn.Linear(n,4,bias=False)
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
        nn.init.zeros_(self.lin.weight)
        self.register_buffer('basis',torch.tensor([[-1.3,-.5,0,.5,1.3],[1,-.6,-.8,-.6,1],[-.35,1,0,-1,.35],[.1,-.35,.5,-.35,.1]],dtype=torch.float32))
    def forward(self,x,p):
        a=self.embed(x)
        b=a.mean(1,keepdim=True).expand_as(a)
        h=(self.mix(torch.cat([a,b],-1))*.36+self.lin(x)*.18).tanh()
        q=(p.clamp_min(1e-7).log()+ h@self.basis).softmax(-1)
        for _ in range(4):
            q=q/q.mean(1,keepdim=True)
            q=q/q.sum(-1,keepdim=True)
        return q

def bases(d):
    v=vol(d,np.arange(len(d['c'])),'blend')
    return base_probability(np.zeros_like(v),v)

def tensors(d,b,inds,device):
    x=torch.as_tensor(d['x'][...,inds].copy(),device=device)
    p=torch.as_tensor(b,device=device,dtype=torch.float32)
    c=torch.as_tensor(d['c'],device=device)
    return x,p,c

def prep(x,stats):
    mu,scale=stats
    return ((x-mu)/scale).nan_to_num(nan=0).clamp(-4,4)

def train(x,p,c,ix,va=None,seed=1,epochs=28,check=(2,5,10,18,28)):
    torch.manual_seed(seed)
    device=x.device
    ix=torch.as_tensor(ix,device=device)
    samp=x[ix].flatten(0,1)[::3]
    mu=samp.nanmean(0).nan_to_num()
    sd=((samp-mu).pow(2).nanmean(0).sqrt()).nan_to_num().clamp_min(1e-6)
    stats=torch.stack((mu,sd))
    x=prep(x,stats)
    mod=Model(x.shape[-1]).to(device)
    opt=torch.optim.AdamW(mod.parameters(),lr=.0025,weight_decay=.10,fused=device.type=='cuda')
    rng=np.random.default_rng(seed)
    y=(c[...,None]<=torch.arange(4,device=device)).float()
    one=(c[...,None]==torch.arange(5,device=device)).float()
    mask=(c>=0).float()
    preds={}
    avg=None
    for ep in range(1,epochs+1):
        mod.train()
        for tr in ix[torch.randperm(len(ix),device=device)].split(24):
            pp=mod(x[tr],p[tr])
            l1=(pp.cumsum(-1)[...,:4]-y[tr]).pow(2).mean(-1)
            l2=-(pp.clamp_min(1e-7).log()*one[tr]).sum(-1)
            diff=(pp-p[tr]).pow(2).mean(-1)
            loss=((l1+.025*l2+.32*diff)*mask[tr]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(mod.parameters(),1.0)
            opt.step()
        with torch.no_grad():
            if avg is None: avg={k:v.clone() for k,v in mod.state_dict().items()}
            else:
                for k,v in mod.state_dict().items(): avg[k].lerp_(v,.333)
        if va is not None and ep in check:
            em=Model(x.shape[-1]).to(device)
            em.load_state_dict(avg)
            em.eval()
            with torch.no_grad(): preds[ep]=em(x[va],p[va]).cpu().numpy()
    return preds,{'state':{k:v.cpu() for k,v in avg.items()},'stats':stats.cpu()}

def load_predict(model_file,xx,pp):
    f=torch.load(model_file,map_location='cpu',weights_only=True)
    x=torch.tensor(xx[...,f['inds']].copy(),dtype=torch.float32)
    p=torch.tensor(pp,dtype=torch.float32)
    m=Model(x.shape[-1]);m.load_state_dict(f['state']);m.eval()
    with torch.inference_mode(): return m(prep(x,f['stats']),p).numpy()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preds',default=None);ap.add_argument('--mode',default='short');ap.add_argument('--final',type=int)
    ap.add_argument('--input',default='/tmp/panel0.npz');ap.add_argument('--seeds',type=int,default=2);ap.add_argument('--device',default='cuda')
    a=ap.parse_args()
    torch.set_num_threads(2)
    d=dict(np.load(a.input)); b=bases(d); inds=select(d,a.mode)
    x,p,c=tensors(d,b,inds,a.device)
    if a.final:
        for seed in range(a.seeds):
            _,f=train(x,p,c,np.arange(100,len(b)-H),seed=seed+321,epochs=a.final)
            f['inds']=inds
            torch.save(f,f'nn_{a.mode}_{seed}.pt')
        quit()
    checks=(2,5,10,18,28)
    out={k:[] for k in checks}; iout=[]
    for tr,va in datesplits(len(b)):
        pr=[train(x,p,c,tr,va,seed=k+321,check=checks)[0] for k in range(a.seeds)]
        for k in checks:out[k].append(np.mean([x[k] for x in pr],axis=0))
        iout.extend(va)
        print('trained fold',va[0],flush=True)
    ix=np.array(iout);out={str(k):np.concatenate(v) for k,v in out.items()}
    np.savez(a.preds or '/tmp/nn_'+a.mode+'.npz',ix=ix,**out)
    report_prob(d,ix,b[ix],'base')
    for n,p in out.items():
        for w in (.35,.7,1):
            report_prob(d,ix,w*p+(1-w)*b[ix],f'nn {a.mode} {n} {w}')

def horizon_blend(middle,short,long):
    """Regularize neural skew separately from the neural tail probabilities."""
    from validate import balance

    def symmetric(p): return .5*(p+p[...,::-1])
    a=.5*(middle+short)
    even=.45*symmetric(middle)+.55*symmetric(long)
    odd=.70*(a-symmetric(a))+.30*(long-symmetric(long))
    return balance(np.maximum(even+odd,1e-6))
