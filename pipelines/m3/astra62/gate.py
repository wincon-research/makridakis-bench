from dataset import *
import torch,torch.nn as nn,torch.nn.functional as F
import json,sys,time
class Gate(nn.Module):
 def __init__(self,dim,w=64,drop=.25,res=.3,abslevel=0,mode=0,**kw):
    super().__init__();self.res=res;self.abslevel=abslevel;self.mode=mode
    self.net=nn.Sequential(nn.Linear(dim+10,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,44*2+8))
    nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    self.register_buffer('mu',torch.zeros(dim));self.register_buffer('scale',torch.ones(dim))
    self.register_buffer('prior',torch.tensor([-1.,.0,-1.,.2,1.,.2,.2,-.3,-.2,-.5,-.1,-.2,1.,.0,.7,-1,-.8,-1,-2,-2,-1,.5]*2))
 def forward(self,X,P,S):
    xn=((X-self.mu)/self.scale).clamp(-5,5)
    if self.abslevel==0:xn[:,81]=0.
    cat=torch.cat([F.one_hot(X[:,3].long(),4),F.one_hot(X[:,4].long(),6)],1)
    zz=self.net(torch.cat([xn,cat],1))
    lo=zz[:,:44].softmax(1) if self.mode==1 else (zz[:,:44]+self.prior).softmax(1)
    hi=(zz[:,44:88]+self.prior).softmax(1)
    k=(torch.arange(1,19,device=X.device)/X[:,1:2]).clamp_max(1)
    w=lo[:,None,:]*(1-k[:,:,None])+hi[:,None,:]*k[:,:,None]
    pred=(torch.clip(P/S[:,None,None],-15,15)*w).sum(2)
    # learn a smooth systematic small correction to location, trend, curvature
    rr=self.res*(zz[:,88:89]+zz[:,89:90]*k+zz[:,90:91]*torch.sqrt(k))
    return pred+rr,rr
def decode(d,p):
    X,P,Y,S,A,W=d
    return np.sinh(np.clip(X[:,82,None]+p*S[:,None],-6.5,6.5))*.075*A[:,None]
def infer_gate(d,net,device):
    net.eval()
    with torch.no_grad():
        preds=[]
        for i in range(0,len(d[0]),512):
            a=[torch.from_numpy(x[i:i+512]).to(device) for x in [d[0],d[1],d[3]]]
            preds.append(net(*a)[0].cpu().numpy())
    return decode(d,np.concatenate(preds))
def gate_train(fold,tag,steps=1800,bs=512,lr=.001,seed=11,lpower=.3,reverse=.25,aug=.25,abslevel=0,mode=0,res=.25,w=64,drop=.25,pen=.003,kindloss=0):
    rs=load();torch.set_num_threads(1);torch.manual_seed(seed);torch.set_float32_matmul_precision('high');device='cuda'
    dl=[];weight=[]
    for typ,fw in [('tr',1.),('agg',aug),('rev',reverse)]:
        if fw>0:
            d=data(rs,fold,typ);dl.append(d)
            weight.append(d[5]**1.2*fw)
    xx,p,y,s,a,ww=[np.concatenate(v) for v in zip(*dl)];mask=np.isfinite(y);del dl
    weight=np.concatenate(weight);assert np.isfinite(xx).all()
    y=np.nan_to_num(y/s[:,None],nan=0).clip(-25,25)
    cfg=dict(dim=xx.shape[1],w=w,drop=drop,res=res,abslevel=abslevel,mode=mode);net=Gate(**cfg).to(device)
    med=np.median(xx[::4],0);spread=np.maximum(np.quantile(xx[::4],.85,axis=0)-np.quantile(xx[::4],.15,axis=0),.5*np.std(xx[::4],axis=0)).clip(.0001,None)
    net.mu.copy_(torch.from_numpy(med));net.scale.copy_(torch.tensor(spread))
    x,p,y,s,mask=[torch.from_numpy(v).to(device) for v in (xx,p,y,s,mask)];samp=torch.tensor(weight/weight.sum(),device=device)
    vd=data(rs,fold,'val')
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.02);sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=steps,pct_start=.08)
    idx=torch.multinomial(samp,steps*bs,replacement=True).reshape(steps,bs)
    for it,I in enumerate(idx,1):
        net.train()
        a,b=net(x[I],p[I],s[I]);tr=y[I];er=a-tr
        loss=((er.square()+.04**2).sqrt()*mask[I]).sum(1)/mask[I].sum(1).clamp_min(1)
        if kindloss:loss=loss/(1+loss.detach()*s[I]*.35)**2
        loss=(loss*s[I]**lpower).mean()+pen*b.abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step()
        if it in [steps//3,2*steps//3,steps]:
            pp=infer_gate(vd,net,device)
            print(tag,fold,it,scores(rs,pp,fold) if fold else '',flush=True)
            if fold:np.save(f'dev/{tag}_{fold}_{it}.npy',pp)
            if it==steps:torch.save({'config':cfg,'state':net.cpu().state_dict()},f'models/{tag}_{fold}.pt');net.to(device)
def gate_predict(d,path):
    st=torch.load(path,map_location='cpu');net=Gate(**st['config']);net.load_state_dict(st['state'])
    return infer_gate(d,net,'cpu')
if __name__=='__main__':gate_train(int(sys.argv[1]),sys.argv[2],**(json.loads(sys.argv[3]) if len(sys.argv)>3 else {}))
