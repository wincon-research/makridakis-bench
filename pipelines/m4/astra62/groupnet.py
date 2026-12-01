"""Cross-sectional denoising within repeated observation-length cohorts. Neighbor selection uses only the past at every endpoint."""
import torch,math,os,copy,numpy as np
from torch import nn
from torch.nn import functional as F
from data import cached
from neural import Data,errors
ROOT=os.path.dirname(os.path.abspath(__file__))
CFG={'YEARLY':(32,192),'MONTHLY':(108,256),'QUARTERLY':(64,224),'DAILY':(84,144),'WEEKLY':(128,144),'HOURLY':(336,224)}
FRACTIONS=np.array([0.,.10,.22,.34,.46,.58,.70,.80,.90,1.])
K=24
class Panel(Data):
 @torch.no_grad()
 def setup(self,off):
    obs=self.n-off;self.obs=obs;n=obs.cpu().numpy();dev=self.device;N=len(n)
    self.ends=(torch.as_tensor(FRACTIONS,device=dev)[:,None]*obs[None]).long()
    self.peer=torch.arange(N,device=dev)[None,:,None].expand(len(FRACTIONS),-1,K).clone().int()
    self.count=torch.zeros(N,device=dev)
    group=np.unique(n)
    gen=torch.Generator(device=dev).manual_seed(142)
    for v in group:
        ni=np.where(n==v)[0];ng=len(ni);ii=torch.as_tensor(ni,device=dev);self.count[ii]=ng
        if ng<3:continue
        ed=(FRACTIONS*v).astype(int);s=self.s;start=self.start[ii,None]
        for j,e in enumerate(ed):
            k=min(max(60,6*self.h),e)
            if k<6:continue
            z=self.y[start+torch.arange(e-k,e,device=dev)]
            log=z.clamp_min(.01).log();c=z-z.mean(1,keepdim=True);dx=torch.diff(log);dz=dx-dx.mean(1,keepdim=True)
            t=torch.linspace(-1,1,k,device=dev)[None,:];det=c-(c*t).sum(1,keepdim=True)/t.square().sum()*t
            def norm(z):return F.normalize(z,dim=1,eps=.0001)
            # history correlation at long and short time scales; do not condition on future cohort responses
            key=F.normalize(torch.cat([norm(c)*.77,norm(det)*.7,norm(dz)*.9,norm(dz[:,-min(20,k-1):])*.5],1),dim=1).half()
            parts=[]
            m=min(K,ng-1)
            for p in range(0,ng,384):
                ix=torch.arange(p,min(ng,p+384),device=dev)
                sim=key[ix]@key.T
                sim+=.035*(self.cat[ii[ix],None]==self.cat[ii][None]).half()
                sim[torch.arange(len(ix),device=dev),ix]=-3
                nnidx=sim.topk(m,dim=1).indices
                parts.append(ii[nnidx][:,torch.arange(K,device=dev)%m])
            self.peer[j,ii]=torch.cat(parts).int()
    return self
 def window2(self,ii,e,L,truth):
    x,e,cat,sd,y=self.window(ii,e,L,truth)
    j=(self.ends[:,ii].T<=e[:,None]).sum(1)-1
    peer=self.peer[j,ii].long();pos=(e[:,None]+torch.arange(-L,0,device=self.device)).clamp_min(0)
    xx=self.y[self.start[peer][:,:,None]+pos[:,None]]
    return x,xx,e,cat,sd,self.count[ii],y
class PM(nn.Module):
 def __init__(self,c):
    super().__init__();self.c=c;self.cat=nn.Embedding(6,6);L,h,s=c['L'],c['h'],c['s']
    self.register_buffer('stepv',torch.arange(1,h+1).float()[None]/h)
    v=self.features(torch.ones(3,L),torch.ones(3,K,L),torch.tensor([L]*3),torch.zeros(3,dtype=torch.long),torch.ones(3),torch.ones(3))
    w=c['w'];self.layer=nn.Sequential(nn.Linear(v[0].size(1),w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.12))
    self.sub=nn.ModuleList([nn.Sequential(nn.Linear(w,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.12),nn.Linear(w,w)) for j in range(3)])
    self.out=nn.Linear(w,h+3+v[1].shape[1]);nn.init.normal_(self.out.weight,std=.002);nn.init.zeros_(self.out.bias)
 def features(self,x,xx,end,cat,sd,ng):
    h,s,L=self.c['h'],self.c['s'],self.c['L'];log=self.c['log']
    a=x.clamp_min(.01).log() if log else x
    p=xx.clamp_min(.01).log() if log else xx
    dl=torch.diff(a).abs().sum(1)/(end-1).clamp(1,L-1)
    sc=(((.55*dl+.45*torch.diff(a[:,-min(h*2+1,L):]).abs().mean(1))*min(h**.5,2.8))+(.002 if log else .002*x[:,-1].abs()+.001))[:,None]
    z=((a-a[:,-1:])/sc).clamp(-50,50)
    # Center/scale each peer against first difference volatility and trend amplitude
    vd=torch.diff(p).abs().sum(2)/(end[:,None]-1).clamp(1,L-1)
    pv=(.7*vd+.3*torch.diff(p[:,:,-min(h*2+1,L):]).abs().mean(2))*min(h**.5,2.8)+(.002 if log else .002*xx[:,:,-1].abs()+.001)
    q=((p-p[:,:,-1:])/pv[:,:,None]).clamp(-50,50)
    # robust peer consensus and loading rescaled to focal variation
    mask=(end[:,None]+torch.arange(-L,0,device=x.device)[None]>=0).float();norm=mask.sum(1,keepdim=True).clamp_min(1)
    zm=(z*mask).sum(1,keepdim=True)/norm;qm=(q*mask[:,None]).sum(2)/norm
    zc=z-zm;qc=q-qm[:,:,None]
    corr=((qc*zc[:,None]*mask[:,None]).sum(2)/((qc.square()*mask[:,None]).sum(2)*(zc.square()*mask).sum(1,keepdim=True)+.05).sqrt()).clamp(-1,1)
    w=(corr*3.).softmax(1)
    peer1=(q*w[:,:,None]).sum(1);peer2=q.sort(1).values[:,(q.size(1)-1)//2]
    sl=(zc*(peer1-peer1.mean(1,keepdim=True))*mask).sum(1,keepdim=True)/((peer1-peer1.mean(1,keepdim=True)).square()*mask).sum(1,keepdim=True).clamp_min(.10)
    pp=peer1*sl.clamp(.18,2.5);res=z-pp
    V=[];anchors=[]
    for v in [z,pp,res,peer2]:
        def pool(z,k):return F.adaptive_avg_pool1d(z[:,None],k)[:,0] if z.size(1)>k else z
        V.extend([pool(v,min(60,L)),v[:,-min(2*h,L):],pool(torch.diff(v),min(L-1,40))])
        for win in [max(4,h//2),h,2*h,min(L,6*h)]:
            a1=v[:,-win:]
            V.extend([a1.mean(1,keepdim=True),a1.std(1,unbiased=False,keepdim=True),a1[:,:max(1,win//3)].mean(1,keepdim=True)])
    # forecast decomposed trend and stable seasonal components using several memory lengths
    def forecast(v,k):
        sea=torch.zeros_like(self.stepv)
        if s>1 and L>=s*2:
            cnt=min(L//s,6);pat=v[:,-cnt*s:].view(-1,cnt,s);pat=(pat-pat.mean(2,keepdim=True)).mean(1);sea=pat.repeat(1,(h+s-1)//s)[:,:h];v=v-pat.repeat(1,(L+s-1)//s)[:,-L:]
        k=min(k,L);z1=v[:,-k:];w=max(1,k//3);dr=(z1[:,-w:].mean(1,keepdim=True)-z1[:,:w].mean(1,keepdim=True))/(k-w)
        lev=.6*v[:,-1:]+.4*v[:,-min(4,L):].mean(1,keepdim=True);return lev+sea+dr*h*self.stepv*.85
    for k in [h+2,3*h,L]:
        anchors.extend([forecast(z,k),forecast(pp,k)+res[:,-min(3,h):].mean(1,keepdim=True),forecast(pp,k)+forecast(res,k)])
    anchors.extend([z[:,-1:]+0*self.stepv,z[:,-h:].mean(1,keepdim=True)+self.stepv*0])
    meta=torch.stack([ng.log()*.18,torch.log(end.float())*.27,corr[:,0],corr.mean(1),sl[:,0].clamp(-4,4),dl/((sc[:,0])+.0001),((sd+.001)/(x[:,-1].abs()+1)).log().clamp(-12,2)*.3,x[:,-1].abs().clamp_min(.1).log()*.3-2.3],1)
    return torch.cat([torch.asinh(torch.cat(V,1)),self.cat(cat),meta],1),torch.stack(anchors,1).clamp(-30,30),a[:,-1:],sc
 def forward(self,x,xx,e,cat,sd,ng):
    f,A,last,sc=self.features(x,xx,e,cat,sd,ng);u=self.layer(f)
    for l in self.sub:u=u+.5*l(u)
    o=self.out(u);h=self.c['h'];z=o[:,:h]+o[:,h:h+1]+o[:,h+1:h+2]*self.stepv+o[:,h+2:h+3]*self.stepv.sqrt()+(A*o[:,h+3:,None].softmax(1)).sum(1)
    p=last+sc*z;return p.clamp(-8,18).exp() if self.c['log'] else p
@torch.no_grad()
def panelpred(net,d,off=0,metric=False):
 net.eval();p=[];v=[]
 for ii in torch.arange(d.N,device=d.device).split(384):
    x,xx,e,cat,sd,ng,y=d.window2(ii,d.n[ii]-off,net.c['L'],off>0);pr=net(x,xx,e,cat,sd,ng);p.append(pr.cpu().numpy())
    if metric:v.append(torch.stack(errors(pr,y,sd),1).cpu().numpy())
 if metric:
    v=np.concatenate(v);return np.concatenate(p),v[np.isfinite(v).all(1)].mean(0)
 return np.concatenate(p)
def train(g,var,iters,full,seed):
 torch.manual_seed(seed);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
 d=Panel(cached(g));h,s=d.h,d.s;off=0 if full else h;d.setup(off);L,w=CFG[g];c=dict(L=L,s=s,h=h,w=w,log=var=='log')
 net=PM(c).cuda();ema=copy.deepcopy(net);pp=list(net.parameters());ep=list(ema.parameters());opt=torch.optim.AdamW(pp,lr=.0008,fused=True,weight_decay=.01)
 best=1e12;em=d.n-off;eligible=torch.where(em>4)[0]
 for it in range(1,iters+1):
    net.train();B=384;ii=eligible[torch.randint(len(eligible),(B,),device='cuda')];n=em[ii]
    hh=torch.where(torch.rand(B,device='cuda')<.23,torch.randint(1,h+1,(B,),device='cuda'),h).minimum(n-4)
    back=n-hh-4;back=torch.where(torch.rand(B,device='cuda')<.5,back.clamp(max=4*h),back);e=n-hh-(torch.rand(B,device='cuda')*(back+1)).long()
    x,xx,e,cat,sd,ng,_=d.window2(ii,e,L,False);pos=e[:,None]+torch.arange(h,device='cuda');mask=pos<n[:,None];y=d.y[d.start[ii,None]+pos.minimum(n[:,None]-1)]
    sh=(torch.randn(B,1,device='cuda')*.16*x[:,-1:]).maximum(-.7*x.min(1,keepdim=True)[0]);gain=(torch.randn(B,1,device='cuda')*.35).exp()
    x=(x+sh)*gain;y=(y+sh)*gain;sd=sd*gain[:,0]
    pr=net(x,xx,e,cat,sd,ng);er=(y-pr).abs();val=er/((pr.abs()+y.abs()).clamp_min(.001)*.07)+er/(sd+.0015*x[:,-1].abs()+.001)[:,None]/1.9
    loss=((val*mask).sum(1)/mask.sum(1)).mean();opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(pp,1.5);opt.step()
    for v in opt.param_groups:v['lr']=min(1.,it/65)*(.000075+.0007*(1+math.cos(math.pi*it/iters))*.5)
    with torch.no_grad():torch._foreach_lerp_(ep,pp,max(.008,1/(it+1)))
    if it%500==0 or it==iters:
        if off:
            p,v=panelpred(ema,d,off,True);sco=v[0]/14+v[1]/1.9;print(g,var,it,v,flush=True)
        else:sco=-it
        if sco<best:
            best=sco;tag=g+'_panel_'+var+'_'+str(seed)+('_full' if full else '');torch.save((c,ema.state_dict()),ROOT+'/models/'+tag+'.pt')
            if off:np.save('/tmp/research/'+tag+'.npy',p)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--groups',nargs='+',default=list(CFG));ap.add_argument('--var',default='log');ap.add_argument('--iters',type=int,default=3000);ap.add_argument('--seed',type=int,default=262);ap.add_argument('--full',action='store_true');a=ap.parse_args()
 for g in a.groups:train(g,a.var,a.iters,a.full,a.seed)
