import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='2'
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np, sys, time
from data import H,split,unpack,metrics,row_weights
from gate import features,prior
from adapt import NS

def prepare(d,v,mean=None,sd=None,sel=None,device='cuda'):
    f=features(d,v%4)
    if mean is None:
        mean=f[sel].mean(0); sd=f[sel].std(0).clip(.028,None)
    ff=((f-mean)/sd).clip(-7,7)
    vol=(.19*d['E'][:,2]+.42*d['E'][:,3]+.39*d['E'][:,-7]+.022).clip(.025,1.2).astype(np.float32)
    a=d['A'].copy()
    lev=d['E'][:,54,None]
    a[:,:,:2]=(a[:,:,:2]-lev[:,:,None])*a[:,:,3:4]
    a[:,:,:3]=np.arcsinh(a[:,:,:3]/(vol[:,None,None]*.7+.02)).clip(-5.,5.)
    a[:,:,4]=a[:,:,4]/(vol[:,None]+.1)
    gg=d['G'].copy()
    si=(np.arange(H)[None,:]+d['meta'][:,1,None])/(d['meta'][:,4,None])
    cos=np.cos(si*2.*np.pi); sin=np.sin(si*2.*np.pi)
    mn=d['meta'][:,4,None]
    g=np.dstack([gg[:,:,0]/18.,gg[:,:,1],gg[:,:,2]/5.,gg[:,:,4],gg[:,:,5]-gg[:,:,4],gg[:,:,8],gg[:,:,11],gg[:,:,12],
                 cos*(mn>1),sin*(mn>1),np.cos(si*4.*np.pi)*(mn>1),np.sin(si*4.*np.pi)*(mn>1)]).astype(np.float32)
    base=prior(d)
    p2=(d['P']-base[:,:,None]).clip(-4.,4.)
    if v%4 in (0,1):
        sf=np.maximum(.05,.08+.60*vol)
    else:
        sf=np.maximum(.05,.04+.83*vol)
    return [torch.from_numpy(x).to(device) for x in (ff,a,p2,g,base,sf)],mean,sd

class Net(nn.Module):
    def __init__(self,nf,variant):
        super().__init__()
        self.variant=variant
        p=.26 if variant%2==0 else .34
        sz=68 if variant%2==0 else 48
        self.static=nn.Sequential(nn.Dropout(p*.58),nn.Linear(nf,sz),nn.LayerNorm(sz),nn.SiLU(),nn.Dropout(p))
        self.path=nn.Sequential(nn.Conv1d(5,20,5,padding=2),nn.SiLU(),
                 nn.Conv1d(20,26,5,padding=6,dilation=3),nn.SiLU(),
                 nn.Conv1d(26,28,5,padding=16,dilation=8),nn.SiLU(),nn.Dropout1d(.05))
        self.fuse=nn.Sequential(nn.Linear(sz+28*4+5*3,72),nn.LayerNorm(72),nn.SiLU(),nn.Dropout(p))
        self.cond=nn.Sequential(nn.Linear(NS+12,48),nn.LayerNorm(48),nn.SiLU(),nn.Dropout(p*.8))
        self.pred=nn.Sequential(nn.Linear(120,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(p),nn.Linear(64,8))
        self.gate=nn.Linear(72,NS)
        self.deriv=nn.Linear(72,7)
        prior_w=torch.full([NS],-2.4)
        for j,v in ((11,.42),(15,.2),(20,.0),(16,-.1),(21,-.35),(13,-.5),(4,-.7),(17,-.35),(18,-.65),(19,-.40)):
            prior_w[j]=v
        self.register_buffer('prior_weight',prior_w)
        for lay in (self.pred[-1],self.deriv,self.gate):
            nn.init.zeros_(lay.weight)
            nn.init.zeros_(lay.bias)
    def forward(self,f,a,s,g,b,vol):
        if self.training:
            f=f+torch.randn_like(f)*.084
            a=a+torch.randn_like(a)*.034
        xx=self.static(f)
        tx=self.path(a.transpose(1,2))
        zz=torch.cat([F.avg_pool1d(tx,16).flatten(1), a[:,-3:].flatten(1),xx],1)
        zz=self.fuse(zz)
        dy=self.deriv(zz)
        qw=self.gate(zz)
        w=torch.softmax(qw+self.prior_weight[None,:],dim=1)
        lin=(w[:,None,:]*s).sum(2)
        zq=self.cond(torch.cat([torch.asinh(s/(vol[:,None,None]+.04)),g],dim=2))
        z=self.pred(torch.cat([zz[:,None,:].expand(-1,H,-1),zq],dim=2))
        hh=g[:,:,1].clip(0,1)
        vv=(vol[:,None]+.035)
        # A smooth shift and growth factor plus a bounded phase-aware correction.
        loc=b+lin+.68*vv*torch.tanh(dy[:,0,None]+dy[:,1,None]*hh)+.48*vv*torch.tanh(z[:,:,0])+.20*torch.tanh(dy[:,5,None])*g[:,:,3]
        lc=.26+1.20*F.softplus(dy[:,2,None]+dy[:,3,None]*hh+.65*z[:,:,1])
        rc=.26+1.20*F.softplus(dy[:,4,None]+dy[:,6,None]*hh+.65*z[:,:,2])
        lc=lc*vv*(.68+.32*torch.sqrt(hh))
        rc=rc*vv*(.68+.32*torch.sqrt(hh))
        dl=(F.softplus(z[:,:,3])+.5)
        dr=(F.softplus(z[:,:,4])+.5)
        # Ordered conditional log quantiles at probabilities 1%, 4%, 10%,
        # 23%, 50%, 77%, 90%, 96%, 99%.
        q=torch.stack([loc-(1.35+.62*dl)*lc,loc-(1.09+.35*dl)*lc,loc-1.0*lc,loc-.57*lc,loc,
                       loc+.57*rc,loc+1.*rc,loc+(1.09+.35*dr)*rc,loc+(1.35+.62*dr)*rc],dim=2)
        shift=(-.40*(1.25*lc)**2+.04*(rc-lc)).clamp(-.95,.04)
        correction=(.10+vv*.46)*torch.tanh(.66*z[:,:,5]+.78*z[:,:,6]*hh+.50*z[:,:,7]*torch.abs(g[:,:,3]))
        p=loc+shift+correction
        return p,q

Q=np.array([.01,.04,.10,.23,.50,.77,.90,.96,.99],dtype=np.float32)

def dist_point(q):
    # Numerical conditional inverse-actual median in a bounded log distribution.
    p0=np.linspace(.013,.987,37)
    ix=np.clip(np.searchsorted(Q,p0,side='right')-1,0,7)
    w=(p0-Q[ix])/(Q[ix+1]-Q[ix])
    jj=q[:,:,ix]*(1-w)+q[:,:,ix+1]*w
    ww=np.exp(np.clip(q[:,:,4:5]-jj,-5.,3.25))
    cdf=(np.cumsum(ww,axis=2)-ww*.5)/ww.sum(axis=2,keepdims=True)
    ind=np.clip((cdf<.5).sum(2)-1,0,len(p0)-2)
    j0=np.take_along_axis(jj,ind[:,:,None],axis=2)[:,:,0]
    j1=np.take_along_axis(jj,ind[:,:,None]+1,axis=2)[:,:,0]
    c0=np.take_along_axis(cdf,ind[:,:,None],axis=2)[:,:,0]
    c1=np.take_along_axis(cdf,ind[:,:,None]+1,axis=2)[:,:,0]
    lam=np.clip((.5-c0)/np.maximum(c1-c0,1e-8),0,1)
    return j0*(1-lam)+j1*lam

def infer(d,path,device='cpu',qweight=0):
    art=path if isinstance(path,dict) else torch.load(path,map_location=device,weights_only=False)
    v=art['variant']
    mdl=Net(len(art['mean']),v).to(device)
    mdl.load_state_dict(art['net'])
    mdl.eval()
    dd,_,_=prepare(d,v,art['mean'],art['sd'],device=device)
    qs=[]; ps=[]
    with torch.inference_mode():
        for j in range(0,len(d['F']),384):
            p,q=mdl(*[x[j:j+384] for x in dd])
            ps.append(p.cpu().numpy())
            if qweight:qs.append(q.cpu().numpy())
    out=np.vstack(ps)
    return out if not qweight else (1-qweight)*out+qweight*dist_point(np.vstack(qs))

def train(d,fold,var,seed,epmax):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.allow_tf32=True
    torch.set_float32_matmul_precision('high')
    dvc='cuda'; tf,vf=split(d,fold)
    dd,mean,sd=prepare(d,var,sel=tf.any(1),device=dvc)
    ti=torch.from_numpy(np.where(tf.any(1))[0]).to(dvc)
    vi=np.where(vf.any(1))[0]
    vti=torch.from_numpy(vi).to(dvc)
    w=torch.from_numpy(row_weights(d,tf).astype('f')).to(dvc)
    mask=torch.from_numpy(tf).to(dvc)
    tt=torch.from_numpy(np.nan_to_num(d['Y'],nan=0.)).to(dvc)
    probs=torch.tensor(Q,device=dvc)
    qw=torch.tensor([.35,.5,.75,.85,1,.85,.65,.45,.3],device=dvc)
    model=Net(len(mean),var).to(dvc)
    acc=Net(len(mean),var).to(dvc); acc.load_state_dict(model.state_dict())
    opt=torch.optim.AdamW(model.parameters(),lr=.0013,weight_decay=.04)
    print('QNet',fold,var,seed,len(ti),len(vti),time.strftime('%T'),flush=True)
    pp0=[]; qual=[]; out=prior(d); Fq=d['meta'][:,5].astype(int)
    for ep in range(1,epmax+1):
        model.train()
        for idx in ti[torch.randperm(len(ti),device=dvc)].split(480):
            p,q=model(*[x[idx] for x in dd])
            y=tt[idx]; de=dd[-2][idx]-y; e=p-y
            loss0=torch.sqrt(e*e+.017**2)
            if var<4:
                es=torch.expm1(e.clamp(-4.,2.5))
                weight=torch.exp((de-(1.6+.28*(var%4))).clamp(0,6))
                loss0=torch.sqrt(es*es+.015**2)/weight+.07*loss0
            else:
                weight=torch.exp((.87*de).clamp(-1.7,1.75+.19*(var%4)))
                loss0=weight*loss0
            u=y[:,:,None]-q
            v=(u.abs()*.5+(probs[None,None,:]-.5)*u)
            qloss=(v*qw).mean(2)
            ww=w[idx,None]*mask[idx]
            if var%4 in (2,3):
                s0=dd[-1][idx,None].clamp(.06,.33)
                ww=ww*(.13+s0).pow(-.37)
            los=((loss0+(.68 if var%2==0 else 1.03)*qloss)*ww).sum()/ww.sum().clamp_min(1.)
            opt.zero_grad(set_to_none=True)
            los.backward()
            nn.utils.clip_grad_norm_(model.parameters(),.9)
            opt.step()
            with torch.no_grad():
                if ep>=2:
                    a=.988 if ep>=4 else .94
                    torch._foreach_lerp_(list(acc.parameters()),list(model.parameters()),1.-a)
                else: acc.load_state_dict(model.state_dict())
        for pg in opt.param_groups:
            pg['lr']=.00026+.00104*(.5+.5*np.cos(ep*np.pi/epmax))
        if ep in (3,6,9,13,18,25,33,44,58) or ep==epmax:
            if len(vi):
                acc.eval(); pp=[]; qq=[]
                with torch.inference_mode():
                    for ix in vti.split(512):
                        p,q=acc(*[x[ix] for x in dd]);pp.append(p.cpu().numpy());qq.append(q.cpu().numpy())
                p=np.vstack(pp); q=dist_point(np.vstack(qq)).astype(np.float32)
                pp0.append((ep,p)); qual.append(q)
                out[vi]=p;metrics(out,d['Y'],vf,Fq,f'Q{var} {ep} p')
                out[vi]=.6*p+.4*q;metrics(out,d['Y'],vf,Fq,f'Q{var} {ep} mix')
            else:
                torch.save(dict(net=acc.state_dict(),mean=mean,sd=sd,variant=var),f'/tmp/research/qnet_{var}_0_{seed}_{ep}.pt')
    if pp0:
        np.savez_compressed(f'/tmp/research/qnet_{var}_{fold:g}_{seed}.npz',i=vi,q=np.array([p for ep,p in pp0]),dist=np.array(qual),steps=np.array([ep for ep,p in pp0]))

if __name__=='__main__':
    with np.load('/tmp/research/data.npz') as fi:d={k:fi[k] for k in ('F','G','Y','A','meta')}
    with np.load('/tmp/research/extra.npz') as fi:d.update({k:fi[k] for k in fi.files})
    folds=[float(v) for v in sys.argv[1].split(',')]
    vs=[int(v) for v in sys.argv[2].split(',')]
    ss=[int(v) for v in sys.argv[3].split(',')]
    e=int(sys.argv[4])
    for s in ss:
        for v in vs:
            for f in folds:train(d,f,v,s,e)
