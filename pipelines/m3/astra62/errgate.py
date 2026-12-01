import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
from common import *
from dataset import generate,data
from gpnet import reform
from numba import njit
import json,sys
@njit(cache=True)
def create(X,P,Y,S,times,qt,qsc,m,h):
    # prequential summaries: errors of forecasts made at previous origins, only outcomes already observed by qt
    nq=len(qt);js=np.array([0,3,4,6,7,9,12,15,18,19,25,26,29,34,36,43]);J=len(js)
    ex=np.zeros((nq,2*J+12),np.float32);corr=np.zeros((nq,18,8),np.float32)
    for a in range(nq):
        t=qt[a];s=qsc[a]
        ab=np.zeros(J);bias=np.zeros(J);ws=0.;se=np.zeros(m);nw=np.ones(m)*2.
        be=np.zeros(2);bw=np.ones(2)*2.;eb2=0.;en=0.;recent=np.zeros(2);nr=np.ones(2)*2.
        for j,o in enumerate(times):
            if o>=t:break
            ma=min(h,t-o);w0=np.exp(-(t-o-1)/(3.*h));w1=np.exp(-(t-o-1)/(1.*h))
            for k in range(ma):
                yf=Y[j,k]
                if not np.isfinite(yf):continue
                # time-decayed per-window normalization: loss measured relative to the uncertainty available then
                w=w0/max(2,h)*min(1.,max(0.,o-2.)/4+.2);sc=max(.012,.42*s+.58*S[j])
                bs=.30*P[j,k,4]+.20*P[j,k,12]+.30*P[j,k,26]+.20*P[j,k,34]
                er=max(-8.,min(8.,(yf-bs)/sc));ws+=w;eb2+=w*abs(er);en+=w*(er>0)
                for u in range(J):
                    e=max(-10.,min(10.,(yf-P[j,k,js[u]])/sc))
                    ab[u]+=w*(abs(e)-abs(er));bias[u]+=w*e
                g=int(k>=h//2);be[g]+=w*er;bw[g]+=w
                w2=w1/max(1,h);recent[g]+=w2*er;nr[g]+=w2
                # season-specific recent bias from causal historical one- to multi-step forecasts
                idx=(o+k)%m;se[idx]+=w*er;nw[idx]+=w
        den=max(.001,ws)
        ex[a,:J]=ab/(den+.5);ex[a,J:2*J]=bias/(den+1)
        ex[a,2*J:]=np.array([np.log(den+1),eb2/(den+1),en/(den+.1),be[0]/bw[0],be[1]/bw[1],recent[0]/nr[0],recent[1]/nr[1],
            np.min(ab)/(den+.5),np.std(ab)/(den+.5),np.std(se/nw),np.mean(se/nw),s])
        for k in range(h):
            u=k/max(1,h-1);q=(1-u)*be[0]/bw[0]+u*be[1]/bw[1];qe=(1-u)*recent[0]/nr[0]+u*recent[1]/nr[1]
            sea=se[(t+k)%m]/nw[(t+k)%m]-np.mean(se/nw)
            corr[a,k]=np.array([q,qe,sea,sea*.8+q,bias[2]/(den+1),bias[6]/(den+1),bias[11]/(den+1),bias[14]/(den+1)])
    return ex,corr
def error_data(rs,dq,ds,kind,dev='cuda'):
    vs=reform(rs,kind)
    X,P,Y,S,A,W=ds;xx,pp,yy,ss,aa,ww=dq;xpos=qpos=0
    EV=[];CO=[];rows=[]
    for r in vs:
        n=len(r['y']);h=r['horizon'];m=r['season_length']
        times=np.arange(n-1,2,-2)[::-1];qt=np.array([n]) if kind=='val' else times
        js=slice(xpos,xpos+len(times));qs=slice(qpos,qpos+len(qt))
        fx,corr=create(X[js],P[js],Y[js],S[js],times,qt,ss[qs],m,h)
        EV.append(fx);CO.append(corr);xpos+=len(times);qpos+=len(qt)
        rows.extend([(r['frequency'],r['category'],n,int(n-t)) for t in qt])
    ex=np.concatenate(EV);co=np.concatenate(CO)
    # aligned group summaries; no labels beyond each group's common cutoff
    groups={}
    for i,(f,c,n,b) in enumerate(rows):
        k=(f,c,n,b)
        if k not in groups:groups[k]=[]
        groups[k].append(i)
    cm=np.zeros((len(ex),12))
    for ids in groups.values():cm[ids]=ex[ids,-12:].mean(0)*len(ids)/(len(ids)+6.)
    p=np.clip(pp/ss[:,None,None],-16,16);js=[4,12,26,36]
    centre=p[:,:,js].mean(2)
    corrected=np.concatenate([p,centre[:,:,None]+co[:,:,:4],p[:,:,js]+co[:,:,4:]],2)
    return [torch.tensor(v,device=dev,dtype=torch.float32) for v in [np.column_stack([xx,ex,cm]),corrected,yy/ss[:,None],ss,aa,ww]]
class EGate(nn.Module):
 def __init__(self,D,K,w=72,drop=.32,res=.4):
    super().__init__();self.res=res;self.K=K
    self.register_buffer('mu',torch.zeros(D));self.register_buffer('sd',torch.ones(D))
    self.net=nn.Sequential(nn.Linear(D+10,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,K+4))
    nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x,p):
    u=((x-self.mu)/self.sd).clamp(-5,5)
    o=self.net(torch.cat([u,F.one_hot(x[:,3].long(),4),F.one_hot(x[:,4].long(),6)],1))
    w=o[:,:self.K].softmax(1);v=(p*w[:,None,:]).sum(2)
    t=(torch.arange(1,19,device=x.device)/x[:,1,None]).clamp_max(1)
    c=o[:,self.K:];z=self.res*(c[:,:1]+c[:,1:2]*t+c[:,2:3]*t.sqrt()+c[:,3:4]*t.square())
    return v+z,z
def infer(net,vd):
    x,p,y,s,a,w=vd;net.eval()
    with torch.no_grad():v=torch.cat([net(x[i:i+512],p[i:i+512])[0] for i in range(0,len(x),512)])
    return (torch.sinh((v*s[:,None]+x[:,82,None]).clip(-6.5,6.5))*.075*a[:,None]).cpu().numpy()
def train(fold,tag,seed=188,steps=1700,drop=.34,res=.42,power=.40,rev=.09,aug=.35):
    rs=load();vs=split(rs,fold);dev='cuda';torch.manual_seed(seed);torch.set_num_threads(1);td=[];w=[]
    for k,fw in [('tr',1),('rev',rev),('agg',aug)]:
        ds=data(rs,fold,k);dd=error_data(vs,ds,ds,k,dev);td.append(dd);w.append(dd[-1]**1.2*fw)
        if k=='tr':vd=error_data(vs,data(rs,fold,'val'),ds,'val',dev)
    x,p,y,s,a,ww=[torch.cat(v) for v in zip(*td)];del td
    cfg=dict(D=x.shape[1],K=p.shape[2],drop=drop,res=res);net=EGate(**cfg).to(dev);nx=x[::6].cpu().numpy()
    net.mu.copy_(torch.tensor(np.median(nx,0)));net.sd.copy_(torch.tensor(np.maximum(np.quantile(nx,.85,axis=0)-np.quantile(nx,.15,axis=0),.5*np.std(nx,axis=0)).clip(.0001,None)))
    wt=torch.cat(w);idx=torch.multinomial(wt,steps*512,replacement=True).view(steps,512)
    mask=y.isfinite();yt=y.nan_to_num().clip(-20,20);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.025);sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0013,total_steps=steps,pct_start=.08)
    for it,I in enumerate(idx,1):
        net.train();v,z=net(x[I],p[I]);er=((v-yt[I]).square()+.035**2).sqrt()
        el=(er*mask[I]).sum(1)/mask[I].sum(1).clamp_min(1)
        loss=(el*s[I]**power/(1+.25*el.detach()*s[I])**2).mean()+.003*z.abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sch.step()
        if it in [steps//2,steps]:
            pred=infer(net,vd);print(tag,it,scores(rs,pred,fold) if fold else '',flush=True)
            if fold:np.save(f'dev/{tag}_{fold}_{it}.npy',pred)
            if it==steps:torch.save({'config':cfg,'state':net.cpu().state_dict()},f'models/{tag}_{fold}.pt')
def error_predict(rs,d,ds,path):
    vd=error_data(rs,d,ds,'val','cpu');st=torch.load(path,map_location='cpu')
    net=EGate(**st['config']);net.load_state_dict(st['state']);return infer(net,vd)
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],**(json.loads(sys.argv[3]) if len(sys.argv)>3 else {}))
