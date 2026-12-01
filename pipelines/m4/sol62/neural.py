import os,sys,math,time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import *

def configure():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.set_float32_matmul_precision('high')

class Data:
    def __init__(self, pack, device='cuda'):
        y,n,h,m,f,c=pack
        self.device=device
        self.w=y.shape[1]
        self.y=torch.as_tensor(y,device=device)
        self.ly=self.y.clamp_min(1e-12).log()
        self.n,self.h,self.m,self.f,self.c=[torch.as_tensor(a,device=device,dtype=torch.long) for a in (n,h,m,f,c)]
        # Cumulative sums of seasonal absolute differences, original units; presamples are masked.
        self.den=torch.zeros_like(self.y)
        for j in np.unique(m):
            ids=self.m==j
            v=self.y[ids]
            z=(v[:,j:]-v[:,:-j]).abs()
            k=torch.arange(j,self.w,device=device)[None,:]
            length=self.n[ids,None]
            z=z*(k>=self.w-length+j)
            self.den[ids,j:]=z.cumsum(-1)
        self.lags=torch.arange(255,-1,-1,device=device)
        self.future=torch.arange(48,device=device)
        self.cycles=torch.arange(1,9,device=device)
        self.phase=torch.arange(24,device=device)
        self.kshort=torch.tensor([2,3,4,6,8,12,18,24,36,54,81,122,192,256],device=device)

    def __len__(self):return len(self.n)

    def batch(self, idx, cut, targets, period_swap=False, aug=0.):
        w=self.w
        device=self.device
        ly=self.ly[idx]
        n=(self.n[idx]-cut).clamp(min=1,max=self.w)
        m=self.m[idx]; h=self.h[idx]; f=self.f[idx]; c=self.c[idx]
        end=(w-1-cut).clamp_min(0)
        p=torch.where(f==4,7,torch.where(f==3,52,m))
        if period_swap: p=m
        if aug>0:
            # Coherent augmentations preserve the local calendar and curve shape.
            d0=self.den[idx,end]/(n-m).clamp_min(1)/self.y[idx,end].clamp_min(1.e-8)
            aa=(1+torch.randn(len(idx),device=device)*aug*.24).clamp(.52,1.65)
            tt=(torch.randn(len(idx),device=device)*(.011+.17*d0.clamp(0.,.65))*aug).clamp(-.15,.15)
            pj=ly[torch.arange(len(idx),device=device),end]
            def gather(q):
                q0=q.clamp(0,w-1)
                vv=ly.gather(1,q0)
                dt=((q-end[:,None]).float()/(h[:,None].float()+1)).clamp(-3,3)
                return pj[:,None]+(vv-pj[:,None])*aa[:,None]+dt*tt[:,None]
        else:
            gather=lambda q: ly.gather(1,q.clamp(0,w-1))
        lidx=end[:,None]-self.lags
        raw=gather(lidx)
        valid=self.lags<n[:,None]
        raw=torch.where(valid,raw,0.)
        # Scale moderately recent levels with at least one entire seasonal cycle.
        refmask=(self.lags<torch.maximum(m,h//3).unsqueeze(-1))&valid
        ref=(raw*refmask).sum(1)/refmask.sum(1).clamp_min(1)
        lv=torch.where(valid,raw-ref[:,None],0.).clamp(-4,4)
        # Tail statistics at a ladder of local widths.
        ix=(256-self.kshort-1).clamp_min(0)
        L=torch.minimum(n[:,None],self.kshort).float()
        L3=(L-1)*0.5
        sums=lv.flip(1).cumsum(1).gather(1,(self.kshort-1)[None,:].expand(len(idx),-1))
        sqs=lv.square().flip(1).cumsum(1).gather(1,(self.kshort-1)[None,:].expand(len(idx),-1))
        ts=(lv*self.lags).flip(1).cumsum(1).gather(1,(self.kshort-1)[None,:].expand(len(idx),-1))
        means=sums/L
        stds=((sqs/L-means.square()).clamp_min(1e-10)).sqrt()
        slopes=(sums*L3-ts)*12/(L.square()-1).clamp_min(1)/L
        trends=means+slopes*L3
        dy=(lv[:,1:]-lv[:,:-1])*valid[:,:-1]
        das=torch.cat((dy[:,-23:].abs(),dy[:,-23:]),dim=1)
        quad=torch.stack((torch.log1p(n.float())/6,torch.log1p(self.n[idx].float()-cut)/8,m.float()/24,h.float()/48),1)
        # Lagged same-phase blocks, their recent and exponentially smoothed seasonal signature.
        fp=self.future[None,:]
        pl=p.clamp(max=24)[:,None]
        phaseix=end[:,None]+1+self.phase-pl
        pix=phaseix[:,None,:]-(self.cycles[None,:,None]-1)*pl[:,None,:]
        pm=(pix>end[:,None,None]-n[:,None,None])&(self.phase[None,None,:]<pl[:,None,:])
        pa=(gather(pix.flatten(1)).reshape_as(pix)-ref[:,None,None]).clamp(-4,4)*pm
        masc=pm.sum(2).clamp_min(1)
        phase_dev=(pa-(pa.sum(2)/masc)[:,:,None])*pm
        phases=(phase_dev*torch.exp(-.21*(self.cycles-1))[None,:,None]).sum(1)/(pm*torch.exp(-.21*(self.cycles-1))[None,:,None]).sum(1).clamp_min(.1)
        pstd=((phase_dev-phases[:,None,:]).square().mul(pm).sum(1)/pm.sum(1).clamp_min(1)).sqrt()
        # Recent local anchor and seasonal naive deviations in log domain.
        out_ref_start=end[:,None]+1-pl+fp%pl
        slv=(gather(out_ref_start)-ref[:,None]).clamp(-4,4)
        slv=slv*(out_ref_start>end[:,None]-n[:,None])
        phase_fore=phases.gather(1,(fp%pl).expand(len(idx),-1))
        annual_ind=end[:,None]+1+fp-p[:,None]
        aly=(gather(annual_ind)-ref[:,None]).clamp(-4,4)*(annual_ind>end[:,None]-n[:,None])*(annual_ind<=end[:,None])
        # Terms encode whether local trajectory is more random-walk or smooth-trending.
        taildn=torch.gather(self.den[idx],1,end[:,None]).squeeze(1)/(n-m).clamp_min(1)
        rden=(taildn/torch.exp(ref)).clamp(2e-7,20)
        logden=rden.log()
        feats=torch.cat([lv[:,-160:],valid[:,-160:].float(),means,stds,slopes*h[:,None],trends,das,quad,
                         pa[:,:4].flatten(1),phases,pstd,aly,slv,logden[:,None]*.15],dim=1).clamp(-6,6)
        # Soft prior gives a stable initial model; output residual is learned.
        movlv=torch.where(m>1,means[:,5]*.55+means[:,2]*.45, .70*lv[:,-1]+.30*means[:,1])
        if targets:
            tg=(gather(end[:,None]+1+fp)-ref[:,None]).clamp(-10,10)
        else: tg=None
        return feats,lv,valid,phase_fore,movlv,ref,tg,rden,f,c,h

class Net(nn.Module):
    def __init__(self, din=619,width=320,depth=4,drop=.07,arch='mlp'):
        super().__init__()
        self.fe=nn.Embedding(8,16)
        self.ca=nn.Embedding(8,12)
        self.arch=arch
        self.scaled='scale' in arch
        self.patched='patch' in arch
        if self.scaled:
            self.scale_proj=nn.Sequential(nn.Linear(160+32+14*4+48+24,128),nn.LayerNorm(128),nn.GELU())
            self.level=nn.Linear(width,7)
            self.seasonhead=nn.Linear(width,26)
            nn.init.normal_(self.level.weight,std=.002)
            nn.init.zeros_(self.level.bias)
            nn.init.normal_(self.seasonhead.weight,std=.002)
            nn.init.zeros_(self.seasonhead.bias)
        if self.patched:
            self.patch=nn.Linear(16,96)
            self.pemb=nn.Parameter(torch.randn(16,96)*.03)
            self.layers=nn.ModuleList([nn.TransformerEncoderLayer(96,4,192,dropout=drop,activation='gelu',batch_first=True,norm_first=True) for _ in range(3)])
            self.patchhead=nn.Linear(96*4,144)
        self.stem=nn.Linear(din+28+(144 if self.patched else 0)+(128 if self.scaled else 0),width)
        self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(approximate='tanh'),nn.Dropout(drop),nn.Linear(width*2,width)) for _ in range(depth)])
        self.norm=nn.LayerNorm(width)
        self.head=nn.Linear(width,48)
        nn.init.normal_(self.head.weight,std=.002)
        nn.init.zeros_(self.head.bias)
        self.sh=nn.Linear(width,1)
        nn.init.zeros_(self.sh.bias)
        nn.init.zeros_(self.sh.weight)
    def forward(self,feats,lv,valid,phase_fore,movlv,_,_tg,_rden,f,c,h):
        xx=[feats,self.fe(f),self.ca(c)]
        if self.patched:
            a=torch.cat((lv.reshape(-1,16,16)[:,:,:8],valid.reshape(-1,16,16)[:,:,:8].to(lv.dtype)),dim=-1)
            # Each adjacent pair is represented by their means and recent fluctuations.
            a1=lv.reshape(-1,16,16)
            a=torch.cat([a1[:,:,::2],a1[:,:,1::2]-a1[:,:,::2]],-1)
            a=self.patch(a)+self.pemb
            for l in self.layers:a=l(a)
            xx.append(self.patchhead(a[:,-4:].flatten(1)))
        if self.scaled:
            dif=(lv[:,-25:][:,1:]-lv[:,-25:][:,:-1]).abs()*valid[:,-25:][:,:-1]
            shortdif=0.65*dif[:,-8:].mean(1)+.35*dif.mean(1)
            sc=(.004+.24*_rden.clamp_max(1)+.26*feats[:,334+6]+.28*shortdif*(h.float()+.001).sqrt()).clamp(.004,.9)
            ls=lv[:,-160:]-lv[:,-1:]
            mp=torch.cat([ls,ls[:,-32:]-ls[:,-33:-1],feats[:,320:376],feats[:,618:666],feats[:,546:570]],1)
            xx.append(self.scale_proj((mp/sc[:,None]).clamp(-10,10)))
        x=self.stem(torch.cat(xx,dim=1))
        for b in self.blocks: x=x+b(x)*.65
        x=self.norm(x)
        if not self.scaled:
            return movlv[:,None]+phase_fore*(.85+self.sh(x).tanh())+self.head(x)
        d=self.level(x)
        t=(torch.arange(1,49,device=x.device)[None,:]/h[:,None]).clamp(max=1.5)
        trend=d[:,0:1]+d[:,1:2]*t+d[:,2:3]*(1-torch.exp(-4*t))+d[:,3:4]*t*t
        m=torch.where(f==2,12,torch.where(f==1,4,torch.where(f==4,7,torch.where(f==5,24,1))))[:,None]
        iph=((torch.arange(48,device=x.device)[None,:])%m).expand(len(x),-1)
        sv=self.seasonhead(x)
        se=sv.gather(1,iph)-((sv[:,:24]*(torch.arange(24,device=x.device)[None,:]<m)).sum(1,keepdim=True)/m)
        currj=lv[:,-1]
        ifTrue=(m.squeeze(1)>1).float()
        l1=currj*(1-ifTrue)+feats[:,323]*ifTrue
        l2=movlv+.15*feats[:,352].clamp(-.15,.15)
        lev=l2+(l1-l2)*torch.sigmoid(d[:,4])
        return lev[:,None]+phase_fore*(.85+self.sh(x).tanh())+sc[:,None]*(trend + .65*self.head(x) + .65*se)

@torch.no_grad()
def infer(net,data,cut=0,bs=1024,ids=None,raw=False):
    net.eval()
    device=data.device
    if ids is None:ids=torch.arange(len(data),device=device)
    dest=[]
    for ii in ids.split(bs):
        ct=data.h[ii]*cut if isinstance(cut,int) else cut[ii]
        x=data.batch(ii,ct,False)
        p=net(*x).float()
        if raw: dest.append(p.cpu().numpy())
        else: dest.append((p.clamp(-6,6)+x[5][:,None]).exp().cpu().numpy())
    return np.concatenate(dest)

def load_net(path,device):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=Net(**d['config']).to(device)
    net.load_state_dict(d['weights'])
    net.eval()
    return net

def logloss(net,x,smooth=.016,alpha=.078,square=0.,weights=None,adaptive=False):
    p=net(*x).float().clamp(-6,6)
    _,_,_,_,_,_,t,d,f,c,h=x
    err=p-t
    if adaptive: smooth=smooth*(.15+d[:,None].sqrt()*1.8).clamp(max=2.5)
    ha=(err.square()+smooth*smooth).sqrt()-smooth
    v=torch.exp(p)-torch.exp(t.clamp(max=6))
    vd=v/d[:,None].clamp_min(.002)
    sc=(smooth/d[:,None].clamp_min(.002)).clamp(max=.23)
    ma=(vd.square()+sc.square()).sqrt()-sc
    sm=2*torch.tanh(ha*.5)
    loss=alpha*ma+sm+square*F.smooth_l1_loss(p,t,beta=.15,reduction='none')
    mask=torch.arange(48,device=p.device)[None,:]<h[:,None]
    out=(loss*mask).sum(1)/h
    return (out if weights is None else out*weights).mean()

def collect_validation(pack,cut=1):
    y,n,h,m,f,c=pack
    offs=np.arange(len(y))
    w=y.shape[1]
    target=y[np.arange(len(y))[:,None],np.minimum(w-1,w-cut*h[:,None]+np.arange(48))]
    den=np.empty(len(y),np.float32)
    for j in np.unique(m):
        ids=m==j
        z=np.abs(y[ids,j:]-y[ids,:-j])
        v=(np.arange(j,w)>=w-n[ids,None]+j)&(np.arange(j,w)<w-cut*h[ids,None])
        den[ids]=(z*v).sum(1)/np.maximum(1,v.sum(1))
    return target,den

def train():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--tag',default='n1')
    ap.add_argument('--mode',default='val',choices=('val','final','v2'))
    ap.add_argument('--arch',default='mlp')
    ap.add_argument('--steps',type=int,default=10000)
    ap.add_argument('--schedule',type=int,default=0)
    ap.add_argument('--batch',type=int,default=1024)
    ap.add_argument('--seed',type=int,default=81)
    ap.add_argument('--width',type=int,default=320)
    ap.add_argument('--depth',type=int,default=4)
    ap.add_argument('--alpha',type=float,default=.078)
    ap.add_argument('--smooth',type=float,default=.014)
    ap.add_argument('--square',type=float,default=.12)
    ap.add_argument('--drop',type=float,default=.07)
    ap.add_argument('--near',type=float,default=0.)
    ap.add_argument('--resume',default='')
    ap.add_argument('--aug',type=float,default=0.)
    ap.add_argument('--adaptive-smooth',action='store_true')
    a=ap.parse_args()
    configure()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    pack0=pack(read_records('/task'),width=640)
    data=Data(pack0)
    y,n,h,m,f,c=pack0
    d=data.device
    tail=0 if a.mode=='final' else (1 if a.mode=='val' else 2)
    test_cut=max(1,tail)
    valids=torch.arange(len(data),device=d)[torch.as_tensor((n-h*test_cut>=np.maximum(5,m+1)) & (np.random.RandomState(1449).rand(len(data))<.26),device=d)]
    v=valids.cpu().numpy()
    vt,vd=collect_validation(pack0,test_cut)
    np.savez('/work/'+a.tag+'_meta.npz',ids=v,ys=vt[v],den=vd[v],h=h[v],f=f[v])
    margin=data.h*tail
    # Training short yearly histories deliberately supported; longer series get diverse vintages.
    min_len=torch.maximum(torch.minimum(data.n//2,(data.m*2).clamp_min(9)),torch.where(data.f<=2,5,16))
    mcut=(data.n-min_len-data.h-margin).clamp(min=0,max=data.w-257)
    tr_ids=torch.where(data.n-min_len-data.h-margin>=0)[0]
    # Modest oversampling for high-frequency data.
    wp=(1./torch.bincount(data.f)[data.f[tr_ids]].float()).pow(.23).clamp_min(1e-3)
    wp=wp/wp.sum()
    config=dict(din=data.batch(tr_ids[:5],margin[tr_ids[:5]]+data.h[tr_ids[:5]],True)[0].shape[1],width=a.width,depth=a.depth,drop=a.drop,arch=a.arch)
    net=Net(**config).to(d)
    if a.resume:
        net.load_state_dict(torch.load(a.resume,map_location=d,weights_only=True)['weights'])
    opt=torch.optim.AdamW(net.parameters(),lr=.0011,weight_decay=.018,fused=True)
    ema={k:p.detach().clone() for k,p in net.named_parameters()}
    ema_net=Net(**config).to(d)
    print(a,config,'train',len(tr_ids),'val',len(v),flush=True)
    t0=time.time()
    best=1e10
    batch=a.batch
    for i in range(1,a.steps+1):
        if (i-1)%80==0:
            itr=torch.multinomial(wp,80*batch,replacement=True).reshape(80,batch)
        idx=tr_ids[itr[(i-1)%80]]
        R=torch.rand(batch,device=d)
        U=torch.rand(batch,device=d)
        maxcut=mcut[idx]
        # A mix of recent and broad windows; include origins cut exactly at available tails.
        dc=torch.where(U<.11+a.near,torch.zeros_like(R),torch.where(U<.80,R.pow(2.75),R))
        sep=(dc*(maxcut+1)).long()
        cut=margin[idx]+data.h[idx]+sep
        x=data.batch(idx,cut,True,aug=a.aug)
        lr=(.00105 if not a.resume else .00048)*min(1.,i/170)*(.14+.86*(1+math.cos(math.pi*i/(a.schedule or a.steps)))*.5)
        opt.param_groups[0]['lr']=lr
        net.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            loss=logloss(net,x,a.smooth,a.alpha,a.square,adaptive=a.adaptive_smooth)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.5)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()),list(net.parameters()),.018 if i>450 else .04)
        if i%500==0 or i==a.steps:
            ema_net.load_state_dict(ema)
            if tail:
                p=infer(ema_net,data,test_cut,ids=valids)
                metric=masked_stats(p,vt[v],h[v],vd[v])
                val=np.nanmean(metric,axis=0)
                score=val[0]+7.8*val[1]
                print(i,'loss',float(loss),'val',val,score,'sec',round(time.time()-t0),flush=True)
            else:
                score=-i
                print(i,'loss',float(loss),'sec',round(time.time()-t0),flush=True)
            if score<best or i==a.steps:
                tag=a.tag if score<best else a.tag+'_last'
                best=min(best,score)
                tmp='/work/'+tag+'.pt'
                torch.save({'config':config,'weights':{k:v.detach().cpu() for k,v in ema.items()}},tmp+'.tmp')
                os.replace(tmp+'.tmp',tmp)
                if tail: np.save('/work/'+tag+'_pred.npy',p)

if __name__=='__main__': train()
