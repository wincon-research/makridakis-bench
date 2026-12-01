"""Multi-resolution training with pooled temporal aggregates and trend/season forecast bases."""
import numpy as np,torch,os,copy,math
from torch import nn
from torch.nn import functional as F
from neural import Data,errors
from data import cached
ROOT=os.path.dirname(os.path.abspath(__file__))
CFG={'YEARLY':(40,192),'MONTHLY':(144,256),'QUARTERLY':(80,224),'DAILY':(96,160),'WEEKLY':(156,160),'HOURLY':(480,224)}
class HNet(nn.Module):
 def __init__(self,c):
    super().__init__();self.c=c;L,h,s,w=c['L'],c['h'],c['s'],c['w'];self.cat=nn.Embedding(6,5)
    self.register_buffer('t',torch.arange(1,h+1).float()[None])
    self.register_buffer('tau',torch.arange(-L+1,1).float()[None])
    d=self.feat(torch.ones(2,L),torch.full((2,),L),torch.tensor([0,1]),torch.ones(2),torch.zeros(2))
    self.input=nn.Sequential(nn.Linear(d[0].size(1),w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(.09))
    self.m=nn.Sequential(nn.Linear(w,w),nn.SiLU(),nn.Dropout(.12),nn.Linear(w,w),nn.LayerNorm(w),nn.SiLU())
    self.nA=d[1].size(1);self.head=nn.Linear(w,self.nA*2+h+5)
    nn.init.normal_(self.head.weight,std=.004);nn.init.zeros_(self.head.bias)
 def feat(self,x,end,cat,sd,aux):
    c=self.c;h,s,L=c['h'],c['s'],c['L'];last=x[:,-1:]
    if c.get('log'):y=x.clamp_min(.01).log()
    else:y=x
    dy=torch.diff(y);sc=(.5*dy[:,-min(2*h,L-1):].abs().mean(1)+.5*dy.abs().sum(1)/(end-1).clamp(1,L-1))*min(2.8,h**.5)
    sc=sc[:,None]+(.002 if c.get('log') else .002*last.abs()+.0001);z=((y-y[:,-1:])/sc).clamp(-80,80)
    V=[];C=[];sea=z[:,-1:]*0.
    # Multiple seasonal aggregations learn the best predictive phase and level.
    if s>1:
        k=min(16,L//s);v=z[:,-k*s:].reshape(-1,k,s);m=v.mean(2,keepdim=True);diff=v-m
        mask=(end[:,None]/s-torch.arange(k-1,-1,-1,device=x.device)[None]).clamp(0,1);wt=mask*.8**torch.arange(k-1,-1,-1,device=x.device)[None,:]
        season=(diff*wt[:,:,None]).sum(1)/(wt.sum(1,keepdim=True)+.3);sf=season.repeat(1,(h+s-1)//s)[:,:h];sea=sf
        V+= [season,diff[:,-1],m[:,:,0]]
        clean=z-season.repeat(1,(L+s-1)//s)[:,-L:]
    else:clean=z
    for a in (z,clean) if s>1 else (clean,):
        # Multi-rate blocks (mean and last) expose slow trend at several resolutions
        for f in [1,2,4,max(3,s),max(6,h//2)]:
            k=min(16 if f==1 else 12,L//f)
            p=a[:,-k*f:].reshape(len(a),k,f)
            V.extend([p.mean(2),p[:,:,-1],p.std(2,unbiased=False)])
    level=.50*clean[:,-1:]+.3*clean[:,-min(3,L):].mean(1,keepdim=True)+.2*clean[:,-min(6,L):].mean(1,keepdim=True)
    damp=.965**self.t;C+=[clean[:,-1:]+self.t*0,level+self.t*0]
    for k in [3,5,h,h+4,2*h,4*h,L]:
        k=min(k,L);a=clean[:,-k:];tau=self.tau[:,-k:];m=(tau+end[:,None]>0).float();num=m.sum(1,keepdim=True).clamp_min(1);cx=(a*m).sum(1,keepdim=True)/num;ct=(tau*m).sum(1,keepdim=True)/num
        slope=(((a-cx)*(tau-ct)*m).sum(1,keepdim=True))/(((tau-ct).square()*m).sum(1,keepdim=True)+.10)
        fl=cx-ct*slope
        resid=a-fl-slope*tau;err=(resid.abs()*m).sum(1,keepdim=True)/num
        di=torch.diff(a,dim=1);mi=(di.size(1)-1)//2;ra=di.sort(1).values[:,mi:mi+1]
        C+= [fl+slope*self.t,level+slope*self.t*damp,level+ra*self.t*damp]
        V+=[cx,slope*3,fl,err,ra]
    A=torch.stack(C,1).clamp(-50,50);dyz=torch.diff(z)
    meta=torch.stack([aux,end.float().clamp(max=L).log()*.4,(last[:,0].abs()+1).log()*.25-2,((sd+.001)/(last[:,0].abs()+.1)).clamp_min(.00001).log()*.3,(dyz==0).float().mean(1),(dyz[:,-min(h,L):]>0).float().mean(1)],1)
    return torch.cat([torch.asinh(torch.cat(V,1)),self.cat(cat),meta],1),A,sea,y[:,-1:],sc
 def forward(self,x,e,cat,sd,aux):
    f,A,sea,last,sc=self.feat(x,e,cat,sd,aux);v=self.input(f);o=self.head(self.m(v)+v);h=self.c['h'];n=self.nA
    w=(o[:,:n,None]+self.t/h*o[:,n:2*n,None]).softmax(1)
    trend=(A*w).sum(1);j=2*n;other=o[:,j:j+h];sf=2*o[:,-1:].sigmoid();t=self.t/h
    # smooth deterministic growth; allow freer seasonal deviations than nonseasonal ones
    z=trend+sf*sea+other*(.35 if self.c['s']==1 else .7)+o[:,-2:-1]+t*o[:,-3:-2]+t.square()*o[:,-4:-3]+t.sqrt()*o[:,-5:-4]
    pred=z*sc+last
    return pred.clamp(-8,18).exp() if self.c.get('log') else pred
@torch.no_grad()
def hpred(net,d,off=0,metric=False):
 net.eval();p=[];v=[]
 for ii in torch.arange(d.N,device=d.device).split(384):
    x,e,c,sd,y=d.window(ii,d.n[ii]-off,net.c['L'],off>0);pr=net(x,e,c,sd,torch.zeros_like(sd));p.append(pr.cpu().numpy())
    if metric:v.append(torch.stack(errors(pr,y,sd),1).cpu().numpy())
 if metric:
    v=np.concatenate(v);return np.concatenate(p),v[np.isfinite(v).all(1)].mean(0)
 return np.concatenate(p)
def pooled(g,full):
 h=int(cached(g)['h']);S={'YEARLY':[('MONTHLY',12),('QUARTERLY',4),('YEARLY',2)],'QUARTERLY':[('MONTHLY',3),('MONTHLY',6),('QUARTERLY',2)],'MONTHLY':[('MONTHLY',1),('MONTHLY',2),('DAILY',20)],'DAILY':[],'WEEKLY':[('DAILY',5)],'HOURLY':[]}[g]
 ys=[];ct=[]
 for gr,k in S:
    d=cached(gr);n=d['lens'];st=n.cumsum()-n;off=0 if full else d['h']
    for i,m in enumerate(n):
        z=d['y'][st[i]:st[i]+m-off]
        if len(z)<max(5+h//2,8)*k:continue
        # vary phase (uncertain calendar phase) and aggregation functional
        for j in range(1 if k==1 else 2):
            phase=(i*13+j*(k//2))%k;q=z[phase:];l=len(q)//k;z1=q[:l*k].reshape(l,k)
            v=z1.mean(1) if j==0 else z1[:,-1]
            ys.append(v);ct.append(d['cats'][i])
 if not ys:return None
 return Data(dict(y=np.concatenate(ys),lens=np.array([len(v) for v in ys]),cats=np.array(ct),h=h,s=cached(g)['s']))
def batch(d,B,L,off):
 n=d.n-off;eligible=torch.where(n>4)[0];ii=eligible[torch.randint(len(eligible),(B,),device=d.device)];n=n[ii];h=d.h
 hh=torch.where(torch.rand(B,device=d.device)<.30,torch.randint(1,h+1,(B,),device=d.device),h).minimum(n-4)
 back=n-hh-4;back=torch.where(torch.rand(B,device=d.device)<.46,back.clamp(max=4*h),back);e=n-hh-(torch.rand(B,device=d.device)*(back+1)).long();x,e,c,sd,_=d.window(ii,e,L,False)
 pos=e[:,None]+torch.arange(h,device=d.device);mask=pos<n[:,None];y=d.y[d.start[ii,None]+pos.minimum(n[:,None]-1)]
 return x,e,c,sd,y,mask
def train(g,var,iters,seed,full=False):
 torch.manual_seed(seed);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
 d=Data(cached(g));od=pooled(g,full);L,w=CFG[g];h=d.h;off=0 if full else h;c=dict(h=h,s=d.s,L=L,w=w,log=var=='log')
 net=HNet(c).cuda();ema=copy.deepcopy(net);pp=list(net.parameters());ep=list(ema.parameters());opt=torch.optim.AdamW(pp,lr=.0008,fused=True,weight_decay=.01);best=1e9
 for it in range(1,iters+1):
    net.train();B=480;odd=od is not None
    main=batch(d,B-144 if odd else B,L,off);aux=torch.zeros(B,device='cuda')
    if odd:
        other=batch(od,144,L,0);x,e,cat,sd,y,mask=(torch.cat([a,b]) for a,b in zip(main,other));aux[-144:]=1
    else:x,e,cat,sd,y,mask=main
    # calibrated mixup of paths after matching their local level/variability. This dampens memorization of idiosyncratic cohort trajectories.
    r=torch.randperm(B,device='cuda');alpha=(torch.rand(B,1,device='cuda')**2)*.35*(torch.rand(B,1,device='cuda')<.65)
    ratio=((sd+.02*x[:,-1].abs())/(sd[r]+.02*x[r,-1].abs()+1e-5)).clamp(.05,20)[:,None];xlast=x[:,-1:]
    xx=x*(1-alpha)+alpha*(xlast+(x[r]-x[r,-1:])*ratio);yy=y*(1-alpha)+alpha*(xlast+(y[r]-x[r,-1:])*ratio)
    mask=mask&(mask[r]|(alpha<.000001));x=xx;y=yy
    gain=(torch.randn(B,1,device='cuda')*.40).exp();shift=(torch.randn(B,1,device='cuda')*.18*xlast).maximum(-.78*x.min(1,keepdim=True)[0])
    x=(x+shift)*gain;y=(y+shift)*gain;sd=sd*gain[:,0]
    pr=net(x,e,cat,sd,aux);err=(pr-y).abs();val=2*err/(pr.abs()+y.abs()).clamp_min(.001)/.14+err/(sd+.002*x[:,-1].abs()+.001)[:,None]/1.9
    loss=((val*mask).sum(1)/mask.sum(1).clamp_min(1)).mean();opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(pp,1.5);opt.step()
    for p in opt.param_groups:p['lr']=min(1.,it/60)*(.000065+.00075*(1+math.cos(math.pi*it/iters))*.5)
    with torch.no_grad():torch._foreach_lerp_(ep,pp,max(.008,1/(it+1)))
    if it%500==0 or it==iters:
        if off:
            p,v=hpred(ema,d,off,True);sco=v[0]/14+v[1]/1.9;print(g,var,it,v,flush=True)
        else:sco=-it
        if sco<best:
            best=sco;tag=g+'_hier_'+var+'_'+str(seed)+('_full' if full else '');torch.save((c,ema.state_dict()),ROOT+'/models/'+tag+'.pt')
            if off:np.save('/tmp/research/'+tag+'.npy',p)
if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--groups',nargs='+',default=['YEARLY','QUARTERLY','MONTHLY','WEEKLY']);ap.add_argument('--var',default='log');ap.add_argument('--iters',type=int,default=3000);ap.add_argument('--seed',type=int,default=941);ap.add_argument('--full',action='store_true');a=ap.parse_args()
 for g in a.groups:train(g,a.var,a.iters,a.seed,a.full)
