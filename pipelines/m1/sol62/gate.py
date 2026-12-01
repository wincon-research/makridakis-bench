import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from data import H,split,metrics,unpack,row_weights
from adapt import NS,NAF,NE
from pathlib import Path
import sys,time

def prior(d):
    return .33*d['P'][:,:,11]+.19*d['P'][:,:,15]+.18*d['P'][:,:,20]+.19*d['P'][:,:,16]+.11*d['P'][:,:,13]

def features(d, variant=0):
    f=d['F']
    idx=np.r_[0:6,7:50,50:194:2,278:334]
    a=f[:,idx]
    n=np.maximum(f[:,0],1.)
    h=f[:,2]
    m=f[:,1]
    p=d['E']
    ff=f[:,3].astype(int)
    cc=f[:,4].astype(int)
    a=np.hstack([a,p,np.log(n)[:,None],np.log(n/h)[:,None],np.eye(3)[ff],np.eye(9)[cc]])
    if variant%4 in (1,2):a=np.hstack([a,(f[:,194:230]-f[:,194:195])*.5])
    if variant%4==3:
        a=np.hstack([a, f[:,6:7]])
    if variant>=12:
        v=(.04+.70*p[:,3]+.30*p[:,-7])[:,None]
        o=np.column_stack([np.log1p(n/m),p[:,0],p[:,28],p[:,37],p[:,42],np.log1p(f[:,6].clip(0,None)),
                  np.cos(n/m*2*np.pi)*(m>1),np.sin(n/m*2*np.pi)*(m>1)])
        a=np.hstack([a,o,np.arcsinh((f[:,194:218]-p[:,54:55])/v),
                np.arcsinh((f[:,278:302])/(.04+v)),
                np.arcsinh(h[:,None]*f[:,[12,16,20,24,28,46,47]]/v)])
    return a.astype(np.float32)

def tensors(d,variant,mean=None,sd=None,sel=None,device='cuda'):
    x=features(d,variant)
    if mean is None:
        mean=x[sel].mean(0); sd=x[sel].std(0).clip(.035,None)
    x=((x-mean)/sd).clip(-6.,6.)
    p=d['P'].copy()
    base=prior(d)
    g=d['G'].copy()
    g[:,:,0]/=18.;g[:,:,2]/=5.;g[:,:,9:11]/=15.
    seas=g[:,:,4].clip(-1.,1.)
    g2=np.stack([g[:,:,0], g[:,:,1],g[:,:,4], g[:,:,5], (g[:,:,6]-g[:,:,13]).clip(-2.,2.),g[:,:,8],g[:,:,11],g[:,:,12]],axis=2)
    if variant>=12:
        mn=d['meta'][:,4:5]
        age=(d['meta'][:,1:2]+np.arange(H)[None,:])/mn*2.*np.pi
        extra=np.dstack([np.cos(age)*(mn>1),np.sin(age)*(mn>1),np.cos(2*age)*(mn>1),np.sin(2*age)*(mn>1),
            (g[:,:,6]-g[:,:,4]-d['P'][:,:,11]).clip(-1.25,1.25),
            (g[:,:,7]-d['P'][:,:,11]).clip(-1.25,1.25)])
        g2=np.concatenate([g2,extra.astype('f')],axis=2)
    aux=np.array([d['E'][:,3], d['E'][:,7], d['E'][:,-7], d['F'][:,46], d['E'][:,54]-d['F'][:,34]]).T.astype(np.float32)
    if isinstance(device,torch.device):
        device=str(device)
    return [torch.from_numpy(v).to(device) for v in (x,p,base,g2,aux)], mean,sd

class Gate(nn.Module):
    def __init__(self,nf,variant):
        super().__init__()
        self.variant=variant
        w=48 if variant%4 in (0,3) else 72
        dr=.16 if variant%4 in (0,1) else .22
        self.common=nn.Sequential(nn.Dropout(dr*.72),nn.Linear(nf,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(dr),
             nn.Linear(w,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(dr))
        self.wts=nn.Linear(w,NS+NS+9)
        self.seas=nn.Sequential(nn.Linear(w+(14 if variant>=12 else 8),36),nn.SiLU(),nn.Dropout(dr),nn.Linear(36,1))
        poly=torch.full((NS,),-2.)
        for j,v in [(0,-.2),(4,-.2),(6,-.5),(7,-.35),(11,.72),(12,-.65),(14,-.9),
                   (15,.30),(16,.40),(17,.16),(18,.12),(19,.08),(20,.15),(21,-.35),(22,-.75),(23,-.25)]:
            poly[j]=v
        self.register_buffer('prior',poly)
        nn.init.zeros_(self.wts.weight);nn.init.zeros_(self.wts.bias)
        nn.init.zeros_(self.seas[-1].weight);nn.init.zeros_(self.seas[-1].bias)

    def forward(self,x,p,b,g,aux):
        if self.training:
            x=x+.11*torch.randn_like(x)
        z=self.common(x)
        q=self.wts(z)
        delta=(p-b[:,:,None]).clamp(-3.,3.)
        fh=g[:,:,1]
        ar=(q[:,:NS]+self.prior[None,:])[:,None,:]
        br=torch.tanh(q[:,NS:2*NS])[:,None,:]
        w=torch.softmax(ar+.5*fh[:,:,None]*br,2)
        m=b+(w*delta).sum(-1)
        v=q[:,2*NS:]
        vl=(aux[:,0]*.6+aux[:,2]*.4).clamp(0.,1.8)
        ss=(fh*1.2).clamp(0.,1.)
        l=.22*torch.tanh(v[:,0,None])*(.30+vl[:,None])
        t=.36*torch.tanh(v[:,1,None])*(.27+vl[:,None])*ss
        mv=.12*torch.tanh(v[:,2,None])*ss*(1-ss)
        sf=.45*torch.tanh(v[:,3,None])*g[:,:,2]+.30*torch.tanh(v[:,4,None])*(g[:,:,3]-g[:,:,2])
        rf=.38*torch.tanh(v[:,5,None])*(aux[:,4,None]).clamp(-1.1,1.1)*torch.exp(-2.*fh)
        sv=self.seas(torch.cat([z[:,None,:].expand(-1,H,-1),g],dim=2))[:,:,0]
        sf=sf+(.070+.22*g[:,:,2].abs())*torch.tanh(sv)
        shift=.80*torch.tanh(v[:,6,None])*(.01+vl[:,None]**2)*(.63+.37*ss)
        p0=m+l+t+mv+sf+rf+shift
        du=.06+.55*F.softplus(v[:,7,None])*(.06+vl[:,None])*(.65+.35*ss)
        df=.11+.55*F.softplus(v[:,8,None])*(.06+vl[:,None])*(.65+.35*ss)
        return p0,du,df

def infer(d,path,device='cpu'):
    art=path if isinstance(path,dict) else torch.load(path,map_location=device,weights_only=False)
    v=art['variant']
    model=Gate(len(art['mean']),v).to(device)
    model.load_state_dict(art['net'])
    model.eval()
    ds,_,_=tensors(d,v,art['mean'],art['sd'],device=device)
    pp=[]
    with torch.inference_mode():
        for j in range(0,len(d['F']),512): pp.append(model(*[v[j:j+512] for v in ds])[0].cpu().numpy())
    return np.vstack(pp)

def train(d, fold, variant, seed, epochs):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    tf,vf=split(d,fold)
    dvc='cuda'
    i,k,n,h,m,f,c,pos,sc=unpack(d)
    ds,mean,sd=tensors(d,variant,sel=tf.any(1),device=dvc)
    ti=torch.from_numpy(np.where(tf.any(1))[0]).to(dvc)
    vi=np.where(vf.any(1))[0]
    w=torch.from_numpy(row_weights(d,tf).astype(np.float32)).to(dvc)
    mask=torch.from_numpy(tf).to(dvc)
    tt=torch.from_numpy(np.nan_to_num(d['Y'],nan=0.)).to(dvc)
    model=Gate(len(mean),variant).to(dvc)
    acc=Gate(len(mean),variant).to(dvc)
    acc.load_state_dict(model.state_dict())
    opt=torch.optim.AdamW(model.parameters(),lr=.00185,weight_decay=.045)
    ps=[]
    out=prior(d)
    wg=0.
    evals=(3,6,9,13,18,25,33,45,60)
    print('gate',fold,variant,seed,len(ti),len(vi),time.strftime('%T'),flush=True)
    for ep in range(1,epochs+1):
        model.train()
        for bii in ti[torch.randperm(len(ti),device=dvc)].split(384):
            p,du,df=model(*[u[bii] for u in ds])
            y=tt[bii]
            e=(p-y)
            de=(ds[2][bii]-y)
            ex=torch.expm1(e.clamp(-4.,3.))
            if variant>=12:
                uu=ds[-1][bii,0,None].clamp(.015,1.65)
                if variant%4 in (0,2):
                    gr=(1.65+.72*uu) if variant%4==0 else (2.12+.51*uu)
                    weight=torch.exp((de-gr).clamp(0,7.))
                    los=(torch.sqrt(ex*ex+.016**2)/weight)+.12*torch.sqrt(e*e+.019**2)
                else:
                    cap=1.38+.86*uu
                    ww=torch.exp(torch.minimum((.89*de).clamp(-1.9,3.),cap))
                    los=ww*torch.sqrt(e*e+.018**2)
                if variant%4 in (0,1):
                    los=los*(.36+uu).pow(-.23)
            elif variant <4:
                # Mixture of exact proportional error and a bounded-log
                # approximation, with tail clipping relative to a fixed prior.
                cap=(1.25,1.65,2.05,2.65)[variant]
                weight=torch.exp((de-cap).clamp(0,8))
                los=torch.sqrt(ex*ex+.019**2)/weight+.11*torch.sqrt(e*e+.018**2)
            elif variant<8:
                cap=(1.25,1.65,2.05,2.65)[variant%4]
                weight=torch.exp((.84*de).clamp(-1.85,cap))
                los=weight*torch.sqrt(e*e+.025**2)
            else:
                cap=(1.35,1.95,2.65,3.0)[variant%4]
                ws=torch.exp((.7*de).clamp(-1.5,cap))
                los=ws*(.3*e.abs()+.7*(torch.sqrt(e*e+.07**2)-.07))
            extra=(.27*e.abs()+.25*e+.5*(torch.abs(e+du)-torch.abs(e))+.27*du+
                .50*(torch.abs(e-df)-torch.abs(e))+.27*df)
            w0=w[bii,None]*mask[bii]
            loss=((los+.08*extra)*w0).sum()/w0.sum().clamp_min(1.)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),.8)
            opt.step()
            with torch.no_grad():
                if ep>=2:
                    a=.985 if ep>=4 else .94
                    torch._foreach_lerp_(list(acc.parameters()),list(model.parameters()),1.-a)
                else:
                    acc.load_state_dict(model.state_dict())
        for grp in opt.param_groups:
            grp['lr']=.00034+.0015*(.5+.5*np.cos(np.pi*ep/epochs))
        if ep in evals or ep==epochs:
            if len(vi):
                acc.eval()
                with torch.inference_mode():
                    out[vi]=torch.cat([acc(*[u[ix] for u in ds])[0] for ix in torch.from_numpy(vi).to(dvc).split(512)]).cpu().numpy()
                ps.append((ep,out[vi].copy()))
                metrics(out,d['Y'],vf,f,f'Gate {variant} {ep}')
            else:
                torch.save(dict(net=acc.state_dict(),mean=mean,sd=sd,variant=variant),
                           f'/tmp/research/gate_{variant}_{fold:g}_{seed}_{ep}.pt')
    if ps:
        np.savez_compressed(f'/tmp/research/gate_{variant}_{fold:g}_{seed}.npz',i=vi,q=np.array([p for ep,p in ps]),steps=np.array([ep for ep,p in ps]))

if __name__=='__main__':
    if len(sys.argv)>5 and sys.argv[5]=='dense':
        with np.load('/tmp/research/dense.npz') as fi:d={k:fi[k] for k in ('F','G','Y','meta','P','E')}
    else:
        with np.load('/tmp/research/data.npz') as fi:d={k:fi[k] for k in ('F','G','Y','meta')}
        with np.load('/tmp/research/extra.npz') as fi:d.update({k:fi[k] for k in fi.files})
    folds=[float(v) for v in sys.argv[1].split(',')]
    vs=[int(v) for v in sys.argv[2].split(',')]
    ss=[int(v) for v in sys.argv[3].split(',')]
    e=int(sys.argv[4])
    for s in ss:
        for v in vs:
            for f in folds:train(d,f,v,s,e)
