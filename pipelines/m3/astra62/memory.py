from localmod import *
from torch import nn
from torch.nn import functional as NF
def prepare(rs,dev,fold=None,d=None,train=False,src0=None):
    if src0 is None:src0=data(load(),fold,'tr') if train else generate(rs,True)
    if d is None:d=generate(rs)
    def mr(dd,kind):
        e=additional(rs,kind,2);o=matrices(dd,e,dev)
        o['x']=torch.as_tensor(np.column_stack([dd[0],e[:,[0,2,3,4,5,6,7]]]),dtype=torch.float32,device=dev)
        o['offt']=o['e'][:,0]-o['e'][:,8]
        inds=[0,1,2,3,4,6,7,8,9,10,11,13,15,16,17,20,21,22,23,24,25,28,29,30,32,33,34,35,36,37,40,41,42,44]
        o['phi']=o['phi'][:,:,inds]
        return o
    return mr(src0,'tr'),mr(d,'val')
def select(src,tar,K,train,seed):
    dev=src['base'].device
    if train:
        # covering many series and origins, rather than all very similar consecutive queries
        inds=torch.randperm(len(tar['n']),device=dev)[:min(34000,len(tar['n']))]
    else:inds=torch.arange(len(tar['n']),device=dev)
    I=torch.zeros((len(inds),K),dtype=torch.int32,device=dev)
    for f in torch.unique(tar['f']):
        si=torch.where(src['f']==f)[0];qi=torch.where(tar['f'][inds]==f)[0]
        if not len(si):continue
        emb=embed(src,2)[si];q=embed(tar,2)[inds[qi]]
        k=min(K,len(si))
        for j in range(0,len(q),192):
            ix=qi[j:j+192];it=inds[ix]
            dd=torch.cdist(q[j:j+192],emb).square();grp=(tar['e'][it,:1]-src['e'][si,0]).abs()
            dd+=.4*(1-torch.exp(-grp/3))
            # forbid using a window that ends at or after the query origin
            dd+=1.e4*(src['offt'][si][None,:]<=tar['offt'][it,None])
            idn=si[dd.topk(k,largest=False,sorted=False)[1]]
            I[ix]=idn.repeat(1,(K+k-1)//k)[:,:K].int()
    return inds,I
class Memory(nn.Module):
 def __init__(self,D,d,w=56,drop=.28,rprior=.16):
    super().__init__();self.d=d;self.rprior=rprior
    self.register_buffer('mu',torch.zeros(D));self.register_buffer('sd',torch.ones(D))
    self.net=nn.Sequential(nn.Linear(D+10,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,2*d+7))
    nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,src,tgt,J,I):
    x=tgt['x'][J];cat=torch.cat([NF.one_hot(tgt['cat'][J],6),NF.one_hot(tgt['f'][J],4)],1)
    o=self.net(torch.cat([((x-self.mu)/self.sd).clip(-4,4),cat],1));d=self.d
    prior=self.rprior*o[:,:d,None];lam=(o[:,d:2*d]-.2).sigmoid()*.30+.012
    ww=(o[:,2*d:2*d+6]).sigmoid()*2
    ft=src['fix'][I]-tgt['fix'][J,None]
    diff=torch.stack([ft.square().mean(2)*1.5,(src['sc'][I]-tgt['sc'][J,None]).abs()*.5,
       (src['cat'][I]!=tgt['cat'][J,None]).float()*.65,(src['abs'][I]-tgt['abs'][J,None]).abs()*.8,
       (src['e'][I,2]-tgt['e'][J,2:3]).abs()*.4,1-torch.exp(-(src['e'][I,0]-tgt['e'][J,:1]).abs()/4)],2)
    dist=(diff*ww[:,None,:]).sum(2)
    kern=(.18+dist)**-1.8*src['w'][I]**.65*src['s'][I]**.35
    # require every support outcome to precede the pseudo-query cutoff, including on the same series
    delta=src['offt'][I]-tgt['offt'][J,None];ks=torch.arange(1,19,device=x.device)
    wt=kern[:,:,None]*src['mask'][I]*(ks<=delta[:,:,None])
    n=wt.shape[0];X=src['phi'][I].reshape(n,-1,d);y=src['tar'][I].reshape(n,-1,1);wt=wt.reshape(n,-1,1)
    r=y-X@prior
    wt=wt/(wt.sum(1,keepdim=True).clamp_min(1e-6));rb=wt/(r.detach().square()+.48**2).sqrt()
    # local empirical Bayes posterior around conditional global coefficient prior
    xw=(rb*X).transpose(1,2);beta=torch.linalg.solve(xw@X+torch.diag_embed(lam),xw@r)
    gain=(o[:,-1:]+1.).sigmoid()
    ans=tgt['base'][J]+(tgt['phi'][J]@(prior+gain[:,:,None]*beta)).squeeze(2)
    return ans,prior
def evaluate(src,tar,net,I,J,bsize=32):
    net.eval()
    with torch.no_grad():pred=torch.cat([net(src,tar,I[k:k+bsize],J[k:k+bsize].long())[0] for k in range(0,len(I),bsize)])
    return (torch.sinh((pred*tar['s'][:,None]+tar['off'][:,None]).clip(-6.5,6.5))*.075*tar['a'][:,None]).cpu().numpy()
def setup_net(src,cfg,dev):
    net=Memory(**cfg).to(dev);x=src['x'][::4].cpu().numpy()
    net.mu.copy_(torch.tensor(np.median(x,0)));net.sd.copy_(torch.tensor(np.maximum(np.quantile(x,.85,axis=0)-np.quantile(x,.15,axis=0),.5*np.std(x,axis=0)).clip(.0001,None)))
    return net
def train(fold,tag,steps=1000,bs=36,K=440,dev='cuda',seed=38,w=56,drop=.33,rprior=.13,lr=.0014):
    torch.set_num_threads(1);torch.manual_seed(seed);torch.set_float32_matmul_precision('high');rs=load();vs=split(rs,fold)
    src,tar=prepare(vs,dev,fold,data(rs,fold,'val'),True)
    inds,nb=select(src,src,K,True,seed);val,near=select(src,tar,K,False,seed)
    cfg=dict(D=src['x'].shape[1],d=src['phi'].shape[2],drop=drop,w=w,rprior=rprior);net=setup_net(src,cfg,dev)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.025);sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=steps,pct_start=.09)
    wt=src['w'][inds]**1.45*torch.where(src['f'][inds]==0,2.4,1.)*(src['n'][inds]/src['e'][inds,0])**.6
    samples=torch.multinomial(wt,steps*bs,replacement=True).view(steps,bs)
    for it,j in enumerate(samples,1):
        net.train();ii=inds[j]
        # stochastic neighborhood thinning encourages smooth adaptation
        I=nb[j][:,torch.randperm(K,device=dev)[:min(210,K)]].long()
        v,p=net(src,src,ii,I);py=src['tar'][ii]+src['base'][ii]
        mask=src['mask'][ii];er=((v-py).square()+.05**2).sqrt()
        loss=((er*mask).sum(1)/mask.sum(1).clamp_min(1)*src['s'][ii]**.40).mean()+.006*p.square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.7);opt.step();sched.step()
        if it in [steps//2,steps]:
            pa=evaluate(src,tar,net,val,near)
            print(tag,it,scores(rs,pa,fold) if fold else '',flush=True)
            if fold:np.save(f'dev/{tag}_{fold}_{it}.npy',pa)
            if it==steps:torch.save({'config':cfg,'state':net.cpu().state_dict(),'K':K},f'models/{tag}_{fold}.pt')
def mem_predict(rs,d,path,dev='cuda',prepared=None):
    st=torch.load(path,map_location=dev);net=Memory(**st['config']).to(dev);net.load_state_dict(st['state'])
    src,tar=prepare(rs,dev,d=d) if prepared is None else prepared
    I,J=select(src,tar,st['K'],False,0);return evaluate(src,tar,net,I,J)
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],**(json.loads(sys.argv[3]) if len(sys.argv)>3 else {}))
