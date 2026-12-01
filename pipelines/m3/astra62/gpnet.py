from gp import *
from gate import Gate
from dataset import generate,data
import torch.nn as nn, torch.nn.functional as F
def reform(rs,kind):
    if kind=='agg':
        ar=[]
        for r in rs:
            y=r['y'];m=r['season_length']
            for rate in ({4:[4],12:[3,12]}.get(m,[])):
                if len(y)//rate<7:continue
                yr=np.mean(y[len(y)%rate:].reshape(-1,rate),1);s=m//rate
                ar.append(dict(r,y=yr,season_length=s,frequency='QUARTERLY' if s==4 else 'YEARLY',horizon=8 if s==4 else 6))
        return ar
    if kind=='rev':return [dict(r,y=r['y'][::-1]) for r in rs]
    return rs
def gp_inputs(rs,datax,kind,K=256,fraction=1.,seed=10,dev='cuda',spacing=2):
    ws={}
    X,P,Y,S,A,W=datax
    pos=0;rs=reform(rs,kind)
    rng=np.random.default_rng(seed);sel=np.arange(len(X)) if fraction==1 else np.sort(rng.choice(len(X),size=int(len(X)*fraction),replace=False))
    loc=np.full(len(X),-1);loc[sel]=np.arange(len(sel))
    for r in rs:
        yr=r['y'];n=len(yr);h=r['horizon'];m=r['season_length']
        for t in list(range(n-1,2,-spacing))[::-1] if kind!='val' else [n]:
            if loc[pos]>=0:
                key=(m,h,min(t,180))
                if key not in ws:ws[key]=[[],[]]
                ws[key][0].append(loc[pos]);ws[key][1].append(yr[max(0,t-180):t])
            pos+=1
    assert pos==len(X)
    S=S[sel];W=W[sel];X=X[sel];Y=Y[sel]/S[:,None];A=A[sel]
    def tensor(x):return torch.as_tensor(x,device=dev)
    out=torch.zeros((len(sel),2*K,18),dtype=torch.float16,device=dev)
    ll=torch.empty((len(sel),2*K,3),dtype=torch.float16,device=dev)
    for m,h in set(key[:2] for key in ws):
        sizes=sorted([key[2] for key in ws if key[:2]==(m,h)])
        L,invL,logd,_=mats(m,max(sizes)+h,K,dev);logd=tensor(logd).float()
        for n0 in sizes:
            ids,ys=ws[m,h,n0]
            ids=np.asarray(ids);ys=np.stack(ys)
            for j in range(0,len(ids),384):
                y=tensor(ys[j:j+384]).float();i=ids[j:j+len(y)]
                y=y/y[:,-1:].abs().clamp_min(1e-5);s=tensor(S[i])
                n=n0-1
                if n<1:out[i]=0;ll[i]=0;continue
                for raw in [0,1]:
                    v=y if raw else torch.asinh(y/.075)
                    inn=invL[:,:n,:n]@torch.diff(v,dim=1).T
                    p=(L[:,n:n+h,:n]@inn).cumsum(1).permute(2,0,1)
                    if raw:p=(torch.asinh((p+v[:,-1:,None])/.075)-torch.asinh(v[:,-1:,None]/.075))
                    kk=slice(raw*K,(raw+1)*K)
                    out[i,kk,:h]=(p/s[:,None,None]).clamp(-16,16).half()
                    for il,(norm,decay) in enumerate([(2,10000.),(1,10000.),(2,15.)]):
                        w=torch.exp(torch.arange(-n+1,1,device=dev)/decay)
                        e=inn.abs() if norm==1 else inn.square()
                        mse=(e*w[None,:,None]).sum(1)/w.sum()
                        l=-(mse.clamp_min(1e-14).log()*(w.sum()/norm)+(logd[:,:n]*w).sum(1)[:,None]).T
                        ll[i,kk,il]=(l-l.mean(1,keepdims=True)).clamp(-6000,6000).half()
    return tensor(X),out,ll,tensor(Y),tensor(S),tensor(A),tensor(W)
class GPNet(nn.Module):
 def __init__(self,D,K=256,w=64,drop=.25,res=.12,abslevel=0):
    super().__init__();self.res=res;self.abslevel=abslevel
    self.register_buffer('mu',torch.zeros(D));self.register_buffer('scale',torch.ones(D))
    self.mlp=nn.Sequential(nn.Linear(D+10,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,w),nn.SiLU(),nn.Dropout(drop))
    self.logit=nn.Linear(w,2*K);nn.init.zeros_(self.logit.weight);nn.init.zeros_(self.logit.bias)
    self.more=nn.Linear(w,7);nn.init.zeros_(self.more.bias);nn.init.zeros_(self.more.weight)
 def forward(self,x,p,ll):
    xn=((x-self.mu)/self.scale).clamp(-5,5);K=p.shape[1]//2
    if self.abslevel==0:xn[:,81]=0.
    u=self.mlp(torch.cat([xn,F.one_hot(x[:,3].long(),4),F.one_hot(x[:,4].long(),6)],1))
    rr=self.more(u);coef=rr[:,:3].sigmoid()*torch.tensor([.52,.40,.15],device=x.device)
    l=(ll.float()*coef[:,None,:]).sum(2)+self.logit(u)
    l1,l2=l.chunk(2,dim=1)
    rat=(rr[:,3:4]-.35).sigmoid()
    weights=torch.cat([(1-rat)*l1.softmax(1),rat*l2.softmax(1)],1)
    base=(p.float()*weights[:,:,None]).sum(1);t=(torch.arange(1,19,device=x.device)/x[:,1:2]).clamp_max(1)
    offset=self.res*(rr[:,4:5]+rr[:,5:6]*t+rr[:,6:7]*torch.sqrt(t))
    return base+offset,offset
def apply_net(vd,net):
    net.eval()
    with torch.no_grad():
        x,p,ll,y,s,a,w=vd
        val=torch.cat([net(x[I],p[I],ll[I])[0] for I in torch.arange(len(x),device=x.device).split(512)])
        return (torch.sinh((val*s[:,None]+x[:,82,None]).clip(-6.5,6.5))*.075*a[:,None]).cpu().numpy()
def train(fold,tag,K=256,steps=2200,seed=13,drop=.26,res=.15,abslevel=0,lpower=.34):
    rs=load();vs=split(rs,fold);device='cuda';torch.set_num_threads(1);torch.manual_seed(seed)
    trainsets=[]
    for kind,frac in [('tr',.8),('agg',.8),('rev',.22)]:
        d=data(rs,fold,kind);gd=gp_inputs(vs,d,kind,K,frac,dev=device);trainsets.append(gd);del d
    x,p,ll,y,s,a,w=[torch.cat(v) for v in zip(*trainsets)];del trainsets
    vd=gp_inputs(vs,data(rs,fold,'val'),'val',K,dev=device)
    cfg=dict(D=x.shape[1],K=K,drop=drop,res=res,abslevel=abslevel);net=GPNet(**cfg).to(device)
    nnx=x[::7].cpu().numpy();net.mu.copy_(torch.tensor(np.median(nnx,0)));net.scale.copy_(torch.tensor(np.maximum(np.quantile(nnx,.85,axis=0)-np.quantile(nnx,.15,axis=0),.5*np.std(nnx,axis=0)).clip(.0001,None)))
    opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.02)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0018,total_steps=steps,pct_start=.07)
    mask=y.isfinite();yt=y.nan_to_num().clip(-30,30)
    wi=w**1.3
    idx=torch.multinomial(wi/wi.sum(),steps*384,replacement=True).reshape(steps,384)
    for it,I in enumerate(idx,1):
        net.train();v,off=net(x[I],p[I],ll[I]);er=((v-yt[I])**2+.04**2).sqrt()
        loss=((er*mask[I]).sum(1)/mask[I].sum(1).clamp_min(1)*s[I]**lpower).mean()+.003*off.abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step()
        if it in [steps//3,steps*2//3,steps]:
            v=apply_net(vd,net)
            print(tag,it,scores(rs,v,fold) if fold else '',flush=True)
            if fold:np.save(f'dev/{tag}_{fold}_{it}.npy',v)
            if it==steps:torch.save({'config':cfg,'state':net.cpu().state_dict()},f'models/{tag}_{fold}.pt')
def gpnet_predict(rs,d,paths,device='cuda',weights=None):
    states=[torch.load(path,map_location=device) for path in paths]
    gpdata=gp_inputs(rs,d,'val',states[0]['config']['K'],dev=device);out=[]
    for st in states:
        net=GPNet(**st['config']).to(device);net.load_state_dict(st['state'])
        out.append(apply_net(gpdata,net))
    return np.average(out,axis=0,weights=weights)
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],**(json.loads(sys.argv[3]) if len(sys.argv)>3 else {}))
