import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import hits

class SeasonNet(nn.Module):
    def __init__(self,width=224,drop=.14,kind=0,lookback=7):
        super().__init__()
        self.kind=kind
        self.lookback=lookback
        self.f=nn.Embedding(8,14)
        self.c=nn.Embedding(8,12)
        self.a=nn.Linear(160+32+88+24+26+6,width)
        self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),nn.GELU(),
                   nn.Dropout(drop),nn.Linear(width*2,width)) for k in range(4)])
        self.pre=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,48),nn.GELU())
        self.phase=nn.Sequential(nn.Linear(44+48+12,116),nn.LayerNorm(116),nn.GELU(),nn.Dropout(drop),
                                  nn.Linear(116,84),nn.GELU(),nn.Linear(84,4))
        self.u=nn.Linear(48,10)
        self.head=nn.Linear(width,48)
        for a in (self.u,self.head,self.phase[-1]):
            nn.init.normal_(a.weight,std=.002)
            nn.init.zeros_(a.bias)
        self.register_buffer('past',torch.arange(-256,0)[None,:])
        self.register_buffer('future',torch.arange(48)[None,:])
        self.register_buffer('pp',torch.arange(24)[None,:])
    def forward(self,x,lv,valid,phase,mov,ref,tg,rd,f,c,h):
        m=torch.where(f==2,12,torch.where(f==1,4,torch.where(f==4,7,torch.where(f==5,24,1))))[:,None]
        kpast=(self.past%m).expand(len(x),-1)
        kfuture=(self.future%m).expand(len(x),-1)
        sv=phase[:, :24]*(self.pp<m)
        # Use a causal seasonal decomposition for the context and estimate smooth trend separately.
        no=(lv-phase.gather(1,kpast))*valid
        sc=(.005+.24*rd.clamp(max=1.)+.33*x[:,342].abs()+.31*(no[:,-1:]-no[:,-13:]).abs().mean(1)).clamp(.004,.98)
        d=no-no[:,-1:]
        md=torch.cat([d[:,-128:]/sc[:,None],lv[:,-32:],valid[:,-32:],x[:,320:408],
                     (sv/sc[:,None]).clamp(-6,6),self.f(f),self.c(c),
                     torch.stack([mov,no[:,-1],ref*.14,rd.clamp_min(1.e-6).log()*.22,sc,h.float()/24],dim=1)],1).clamp(-9,9)
        a=self.a(md)
        for b in self.blocks:a=a+b(a)*.60
        p=self.pre(a)
        slope=self.u(p)
        time=(self.future+1)/h[:,None].float()
        tt=time.clamp(0,1.5)
        q=mov+(no[:,-1]-mov)*slope[:,4].sigmoid()
        pn=q[:,None]+sc[:,None]*(slope[:,0:1]+slope[:,1:2]*tt+slope[:,2:3]*(1-torch.exp(-4.5*tt))+
                                  slope[:,3:4]*tt*tt+.51*self.head(a))
        dz=x[:,426:522].reshape(-1,4,24)
        mask=(self.pp<m)
        m0=dz.sum(2)/m
        cpa=(dz-m0[:,:,None])*mask[:,None,:]
        q1=(self.pp+1)%m;q2=(self.pp-1)%m
        q3=(self.pp+2)%m;q4=(self.pp-2)%m
        ctx=[]
        for ii in (q3,q2,self.pp.expand(len(m),-1),q1,q4):
            z=cpa.gather(2,ii[:,None,:].expand(-1,4,-1)).transpose(1,2)
            r=dz.gather(2,ii[:,None,:].expand(-1,4,-1)).transpose(1,2)
            ss=sv.gather(1,ii)
            v0=x[:,546:570].gather(1,ii)
            ctx.append(torch.cat([z,ss[:,:,None],v0[:,:,None],(r-r[:,:,:1])[:,:,:2]],2))
        inp=torch.cat([torch.cat(ctx,2)/sc[:,None,None],(dz.transpose(1,2)/sc[:,None,None]).clamp(-8,8),
                       p[:,None,:].expand(-1,24,-1),self.f(f)[:,:10,None].transpose(1,2).expand(-1,24,-1),
                       torch.sin(2*np.pi*self.pp/m)[:,:,None],torch.cos(2*np.pi*self.pp/m)[:,:,None]],2).clamp(-10,10)
        prof=self.phase(inp)*mask[:,:,None]
        sh=prof[:,:,0]-prof[:,:,0].sum(1,keepdim=True)/m
        sv2=prof[:,:,1]-prof[:,:,1].sum(1,keepdim=True)/m
        drift=prof[:,:,2]-prof[:,:,2].sum(1,keepdim=True)/m
        comp=(.71+.68*slope[:,5:6].tanh())*sv+(sc[:,None]*sh*.72)
        fphase=comp.gather(1,kfuture)+(sc[:,None]*.13)*sv2.gather(1,kfuture)*tt
        fphase+=(sc[:,None]*.18)*drift.gather(1,kfuture)*(self.future//m).clamp(max=3)
        return pn+fphase*(m>1)

def load_model(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    m=SeasonNet(**ck['config']).to(device)
    m.load_state_dict(ck['weights'])
    return m.eval()
if __name__=='__main__':
    hits.NHits=SeasonNet
    hits.train()
