"""Calibrate historical-match reliability and carry a verified partial continuation to later steps."""
import numpy as np,torch,os,math,copy
from torch import nn
from numba import njit
from combo import knnmerge
from cross import crossgate
from analogs import overlay
ROOT=os.path.dirname(os.path.abspath(__file__))
@njit(cache=True)
def char(y,n,h,s,off):
 z=np.empty((len(n),11),np.float32);st=n.cumsum()-n
 for i in range(len(n)):
    x=y[st[i]:st[i]+n[i]-off];v=np.diff(x);sc=max(np.mean(np.abs(v)),.001*x[-1],.0001)
    ss=np.mean(np.abs(x[s:]-x[:-s])) if len(x)>s else sc
    sig=.35*ss+.35*np.mean(np.abs(v[-min(len(v),2*h):]))+.30*sc+.001*x[-1]+.0001
    z[i,0]=x[-1];z[i,1]=sig;z[i,2]=float(len(x));z[i,3]=ss/sc;z[i,4]=sig/max(1,x[-1]);z[i,5]=v[-min(h,len(v)):].mean()/sc;z[i,6]=np.std(x[-min(len(x),2*h):])/sc;z[i,7]=v.mean()/sc;z[i,8]=np.mean(v==0);z[i,9]=np.median(v)/sc
    z[i,10]=np.mean((v[1:]-v.mean())*(v[:-1]-v.mean()))/(v.std()**2+.0001)
 return z
def extend(raw,cf,dt,base,scale,th):
    n,h=base.shape;out=np.zeros_like(base);con=np.zeros_like(base);age=np.zeros_like(base)
    # carry a high-quality inferred level innovation if the corresponding donor ends early
    w=np.exp(-np.minimum((cf/th)**1.5,16))/(1+.06*dt[:,2].clip(0,10))
    rr=np.arange(n)
    for j in range(h):
        t=np.arange(j+1);cr=w[:,:j+1]*.78**((j-t)/max(h*.4,2))
        k=cr.argmax(1);con[:,j]=cr[rr,k];age[:,j]=(j-k)/h
        delta=raw[rr,k]-base[rr,k]
        out[:,j]=base[:,j]+delta*np.sqrt(np.clip(base[:,j]/np.maximum(base[rr,k],.1),.4,2.5))
    return out,con,age
def design(d,off,base,g,res,ana,cross,native=None,signal=None,condition=None):
    n,h=base.shape;meta=char(d['y'],d['lens'],h,d['s'],off);last=meta[:,0:1];scale=meta[:,1:2]*(.8+np.sqrt(np.arange(1,h+1))[None,:]*.7)
    dp=lambda p:np.clip(p,last-12*scale,last+12*scale)
    X=[];C=[]
    def feat(a):
        a=np.asarray(a);X.append(np.broadcast_to(a,(n,h)).astype('float32'))
    for k in range(2,11):feat(meta[:,k:k+1])
    feat(np.arange(1,h+1)/h);feat((base-last)/scale)
    kn,kgt,exact=knnmerge(res,g);prior=base*(1-kgt)+exact*kgt
    for L in sorted(res):
        p,cf=res[L]
        for j in (0,3,7):feat(np.log(cf[:,j:j+1].clip(.0001,10)))
        feat((p[:,1]-base)/scale)
        C+=[dp(p[:,1])] # near-neighbor precision
    C += [base.copy(),dp(kn),dp(exact)]
    def views(p,cf,dt,th):
        feat(np.log(cf.clip(1e-5,20)));feat(np.log(dt[:,0].clip(1e-5,20)));feat(np.log(dt[:,1].clip(1e-5,20)))
        feat(dt[:,2].clip(0,20));feat(dt[:,3]);feat(dt[:,4])
        feat((p-base)/scale);ext,cred,age=extend(p,cf,dt,base,scale,th)
        feat(cred);feat(age);feat((ext-base)/scale)
        return dp(p),dp(ext)
    p,cf,dt=ana;prior=overlay(prior,p,cf,dt,g);th={'YEARLY':.13,'MONTHLY':.24,'QUARTERLY':.32,'WEEKLY':.4,'DAILY':.65,'HOURLY':.16}[g]
    C.extend(views(p,cf,dt,th))
    if cross is not None:
        ii,ps,cs,ds=cross
        p=base.copy();p[ii]=ps
        cf=np.full_like(p,10.);cf[ii]=cs;dt=np.zeros((n,5,h),np.float32);dt[ii]=ds
        feat((cf<9).astype('float32'))
        w=crossgate(cf,dt,g);prior=prior+w*(p-prior);C.extend(views(p,cf,dt,th))
    if native is not None:
        ii,p=native;can=base.copy();can[ii]=p;C.append(dp(can));m=np.zeros((n,1));m[ii]=1;feat(m)
    if signal is not None:
        sh,cf=signal;by=last*np.exp(np.clip(sh[:,0],-.7,.7))
        C+=[dp(by)];feat(cf[:,0]);feat(cf[:,3]);feat((by-base)/scale)
    if condition is not None:
        v,cr,mu,rel=condition;mu=mu.clip(-.8,.8)
        feat(cr);feat(rel);feat((v-base)/scale);feat(base*np.expm1(mu)/scale)
        C.extend([dp(v),dp(base*np.exp(mu)),dp(prior*np.exp(.78*mu))])
    feat((prior-base)/scale);C=[prior]+C
    for v in C:feat((v-prior)/scale)
    F=np.arcsinh(np.stack(X,axis=2)).clip(-10,10);P=np.stack(C,axis=2).astype('float32')
    return F,P
class Post(nn.Module):
 def __init__(self,c):
    super().__init__();self.c=c;i,k,w=c['i'],c['k'],c['w'];self.register_buffer('mu',torch.zeros(i));self.register_buffer('sd',torch.ones(i))
    self.m=nn.Sequential(nn.Linear(i,w),nn.SiLU(),nn.Dropout(.20),nn.Linear(w,w),nn.Tanh(),nn.Dropout(.15),nn.Linear(w,k))
    self.register_buffer('prior',torch.zeros(k));self.prior[0]=2.0
 def forward(self,x,p):
    v=((x-self.mu)/self.sd).clamp(-5,5)
    if self.training:v=v+torch.randn_like(v)*.06
    w=(self.m(v)+self.prior).softmax(-1)
    pr=(w*p).sum(-1);return pr
@torch.no_grad()
def run(net,F,P):
 net.eval();dev=next(net.parameters()).device;out=[]
 for j in range(0,len(F),512):
    x=torch.as_tensor(F[j:j+512],device=dev);p=torch.as_tensor(P[j:j+512],device=dev);out.append(net(x,p).cpu().numpy())
 return np.concatenate(out)
def infer(file,F,P):
 c,st=torch.load(os.path.join(ROOT,file),map_location='cpu',weights_only=True);net=Post(c);net.load_state_dict(st);net.to('cuda' if torch.cuda.is_available() else 'cpu')
 return run(net,F,P)
def train(g):
 from data import cached
 from evalmodels import get,evaluate
 from retrieval import Ls
 torch.manual_seed(375);d=cached(g);h=d['h'];Y,sc=get(g);base=np.load('/tmp/research/rawgate_'+g+'.npy');N=len(Y)
 R={}
 for L in Ls[g]:
    z=np.load('/tmp/research/'+g+'_knn'+str(L)+'.npz');R[L]=z['pr'],z['cf']
 z=np.load('/tmp/research/'+g+'_analog.npz');ana=z['pr'],z['cf'],z['det']
 cross=None;nat=None;sig=None
 if g in ('YEARLY','MONTHLY','QUARTERLY'):
    z=np.load('/tmp/research/'+g+'_cross.npz');cross=z['idx'],z['pr'],z['cf'],z['det']
 if g=='MONTHLY':
    z=np.load('/tmp/research/MONTHLY_native.npz');nat=z['idx'],z['pr']
 if g=='DAILY':
    z=np.load('/tmp/research/DAILY_signal.npz');sig=z['sh'],z['cf']
 z=np.load("/tmp/research/"+g+"_cond.npz");condition=tuple(z[k] for k in ("v","cr","mu","rel"));F,P=design(d,h,base,g,R,ana,cross,nat,sig,condition);idx=np.random.RandomState(177).permutation(N);tr=idx[:N//2];te=idx[N//2:]
 x=torch.from_numpy(F).cuda();p=torch.from_numpy(P).cuda();t=torch.tensor(Y,dtype=torch.float32,device='cuda');asc=torch.tensor(1/np.where(sc>0,sc,np.inf),dtype=torch.float32,device='cuda')[:,None]
 trt=torch.tensor(tr,device='cuda');c=dict(i=F.shape[2],k=P.shape[2],w=64 if N>5000 else 28)
 net=Post(c).cuda();net.mu.copy_(x[trt].mean((0,1)));net.sd.copy_(x[trt].reshape(-1,x.shape[2]).std(0).clamp_min(.12))
 ema=copy.deepcopy(net);pp=list(net.parameters());ep=list(ema.parameters());opt=torch.optim.AdamW(pp,lr=.0025,weight_decay=.02,fused=True)
 steps=1950 if N>5000 else (1100 if N>1000 else 580)
 for it in range(1,steps+1):
    ix=trt[torch.randint(len(trt),(288 if N>1000 else 96,),device='cuda')]
    z=net(x[ix],p[ix]);er=(t[ix]-z).abs();sm=2*er/(t[ix].abs()+z.abs()).clamp_min(.001)
    change=(p[ix,:,0]-z).abs();loss=sm.mean()/.14+(er*asc[ix]).mean()/1.93+(.04 if N>1000 else .10)*(change*asc[ix]).mean()/1.93
    opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(pp,1.);opt.step()
    for v in opt.param_groups:v['lr']=.00018+.0022*(1+math.cos(math.pi*it/steps))*.5
    with torch.no_grad():torch._foreach_lerp_(ep,pp,max(.016,1/(it+1)))
 pr=run(ema,F,P);old=P[:,:,0]
 v=evaluate(Y[te],pr[te],sc[te]);b=evaluate(Y[te],old[te],sc[te]);print(g,'post',v.round(4),'prior',b.round(4),'relative',round(float(np.mean(v/b)),5),flush=True)
 torch.save((c,ema.state_dict()),ROOT+'/models/'+g+'_post2.pt');np.save('/tmp/research/postpred2_'+g+'.npy',pr)
if __name__=='__main__':
 import sys
 torch.set_num_threads(1)
 for g in sys.argv[1:] or ['YEARLY','MONTHLY','QUARTERLY','DAILY','HOURLY','WEEKLY']:train(g)
