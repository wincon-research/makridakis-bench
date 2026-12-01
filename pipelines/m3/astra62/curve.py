import torch,torch.nn as nn,torch.nn.functional as F,numpy as np
from common import *
from dataset import generate,data
from gpnet import reform
from experts import decomp
from numba import njit
import json,time,sys
@njit(cache=True)
def view(y,m,h,sc):
    n=len(y);z=np.arcsinh(y/(.075*max(1.e-4,abs(y[-1]))));s,sf,ss=decomp(z,m)
    d=z-s[np.arange(n)%m];a=z[-1];b=d[-1];x=np.zeros(132);ph=np.zeros((18,12))
    # horizon-relative pooled/interpolated windows and native-resolution backcast
    for j in range(48):
        off=min(n-1,(j*h)/12.);k=int(off);alpha=off-k
        p=n-1-k;q=max(0,p-1)
        x[j]=((1-alpha)*z[p]+alpha*z[q]-a)/sc;x[48+j]=((1-alpha)*d[p]+alpha*d[q]-b)/sc
    for j in range(30):x[96+j]=(z[max(0,n-1-j)]-a)/sc
    x[126]=np.log(max(1e-5,np.mean(np.abs(y))));x[127]=np.log(max(1e-5,abs(y[0])));x[128]=np.log(max(1e-5,np.max(np.abs(y))));x[129]=np.log(max(1e-5,np.min(np.abs(y))));x[130]=np.median(z);x[131]=np.quantile(z,.8)-np.quantile(z,.2)
    for k in range(18):
        j=(n+k)%m;ph[k,0]=s[j]/sc;ph[k,1]=sf[j]/sc
        if m==1:continue
        for r in range(1,5):
            i=n+(k%m)-r*m
            if i<0:continue
            lo=max(0,i-m//2);hi=min(n,i+(m+1)//2)
            ph[k,1+r]=(z[i]-np.mean(z[lo:hi]))/sc
            ph[k,5+r]=(z[i]-a)/sc
        zz=z[j:n:m]
        if len(zz)>0:ph[k,10]=np.std(zz)/sc;ph[k,11]=(np.mean(zz)-a)/sc
    return np.minimum(12.,np.maximum(-12.,x)),np.minimum(12.,np.maximum(-12.,ph))
def curves_data(rs,d,kind,dev='cuda',spacing=2):
    X,P,Y,S,A,W=d;ex=np.zeros((len(X),132),np.float32);ph=np.empty((len(X),18,12),np.float32);pos=0
    for r in reform(rs,kind):
        n=len(r['y']);m=r['season_length'];h=r['horizon']
        for t in list(range(n-1,2,-spacing))[::-1] if kind!='val' else [n]:
            ex[pos],ph[pos]=view(r['y'][:t],m,h,S[pos]);pos+=1
    assert pos==len(X)
    return [torch.tensor(v,device=dev,dtype=torch.float32) for v in (np.column_stack([X,ex]),np.concatenate([np.clip(P/S[:,None,None],-15,15),ph],axis=2),Y/S[:,None],S,A,W)]
class Curve(nn.Module):
 def __init__(self,D,w=96,drop=.22,res=.6,abslevel=1,adaptive=1):
    super().__init__();self.res=res;self.abslevel=abslevel;self.adaptive=adaptive
    self.register_buffer('mu',torch.zeros(D));self.register_buffer('sd',torch.ones(D))
    self.mlp=nn.Sequential(nn.Linear(D+10,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,w),nn.LayerNorm(w),nn.SiLU())
    self.gate=nn.Linear(w,44);self.coef=nn.Linear(w,8)
    g=w//2
    self.phi=nn.Sequential(nn.Linear(56+5,g),nn.LayerNorm(g),nn.SiLU(),nn.Linear(g,g),nn.SiLU())
    self.decoder=nn.Sequential(nn.Linear(w+g,g),nn.SiLU(),nn.Dropout(drop),nn.Linear(g,1))
    self.film=nn.Linear(w,g)
    for l in [self.gate,self.coef,self.decoder[-1]]:nn.init.zeros_(l.weight);nn.init.zeros_(l.bias)
 def forward(self,X,P,aug=0.):
    xx=((X-self.mu)/self.sd).clamp(-5,5)
    if aug>0:
        noise=torch.randn_like(xx[:,:1])*aug
        for j in [81,221,222,223,224]:
            xx[:,j]+=noise[:,0]/self.sd[j]
    if not self.abslevel:xx[:,81]=0;xx[:,221:225]=0.
    cat=torch.cat([F.one_hot(X[:,3].long(),4),F.one_hot(X[:,4].long(),6)],1)
    u=self.mlp(torch.cat([xx,cat],1))
    w=self.gate(u).softmax(1);b=(w[:,None,:]*P[:,:,:44]).sum(2)
    t=(torch.arange(1,19,device=X.device)/X[:,1,None]).clamp_max(1)
    position=torch.stack([t,t**.5,t**2,(t*2-1).abs(),torch.sin(t*np.pi)],dim=2)
    if self.adaptive:
        feat=self.phi(torch.cat([P,position],2))*(.5+self.film(u).sigmoid()[:,None,:])
        add=self.decoder(torch.cat([feat,u[:,None,:].expand(-1,18,-1)],2)).squeeze(2)
    else:add=0.
    c=self.coef(u);smooth=c[:,:1]+c[:,1:2]*t+c[:,2:3]*torch.sqrt(t)+c[:,3:4]*t*t
    out=self.res*(smooth+add)
    return b+out,out
def inference(net,vd):
    x,p,y,s,a,w=vd;net.eval()
    with torch.no_grad():v=torch.cat([net(x[I],p[I])[0] for I in torch.arange(len(x),device=x.device).split(512)])
    return (torch.sinh((v*s[:,None]+x[:,82,None]).clip(-6.5,6.5))*.075*a[:,None]).cpu().numpy()
def train(fold,tag,steps=1800,bs=384,seed=1,drop=.3,w=96,res=.6,abslevel=1,lr=.001,reverse=.15,agg=.3,lpower=.3,noise=.12,adaptive=1,pen=.002):
    rs=load();vs=split(rs,fold);torch.set_num_threads(1);torch.manual_seed(seed);torch.set_float32_matmul_precision('high');dev='cuda'
    td=[];wt=[]
    for k,fw in [('tr',1),('agg',agg),('rev',reverse)]:
        if fw>0:
            d=curves_data(vs,data(rs,fold,k),k,dev);td.append(d);wt.append(d[-1]**1.1*fw)
    x,p,y,s,a,W=[torch.cat(v) for v in zip(*td)];del td,d
    vd=curves_data(vs,data(rs,fold,'val'),'val',dev)
    cfg=dict(D=x.shape[1],w=w,drop=drop,res=res,abslevel=abslevel,adaptive=adaptive)
    net=Curve(**cfg).to(dev);nx=x[::6].cpu().numpy()
    net.mu.copy_(torch.tensor(np.median(nx,0)));net.sd.copy_(torch.tensor(np.maximum(np.quantile(nx,.85,axis=0)-np.quantile(nx,.15,axis=0),.5*np.std(nx,axis=0)).clip(.0001,None)))
    wt=torch.cat(wt);I=torch.multinomial(wt,steps*bs,replacement=True).view(steps,bs)
    mask=y.isfinite();yt=y.nan_to_num().clip(-40,40);opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.025);sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=steps,pct_start=.09)
    for it,ix in enumerate(I,1):
        net.train();v,of=net(x[ix],p[ix],noise)
        er=((v-yt[ix])**2+.035**2).sqrt()
        el=(er*mask[ix]).sum(1)/mask[ix].sum(1).clamp_min(1)
        loss=(el*s[ix]**lpower/(1+.25*el.detach()*s[ix])**2).mean()+pen*of.abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
        if it in [steps//3,2*steps//3,steps]:
            pred=inference(net,vd);print(tag,it,scores(rs,pred,fold) if fold else '',flush=True)
            if fold:np.save(f'dev/{tag}_{fold}_{it}.npy',pred)
            if it==steps:torch.save({'config':cfg,'state':net.cpu().state_dict()},f'models/{tag}_{fold}.pt')
def predict_curve(rs,d,paths,device='cpu'):
    dd=curves_data(rs,d,'val',device);out=[]
    for path in paths:
        st=torch.load(path,map_location=device);net=Curve(**st['config']).to(device);net.load_state_dict(st['state']);out.append(inference(net,dd))
    return np.mean(out,axis=0)
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],**(json.loads(sys.argv[3]) if len(sys.argv)>3 else {}))
