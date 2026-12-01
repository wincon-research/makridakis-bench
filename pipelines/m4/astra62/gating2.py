import os,numpy as np,torch,json,copy
from torch import nn
from numba import njit,prange
@njit(cache=True)
def feature(y,h,s,cat):
 n=len(y);last=y[-1];dx=np.diff(y);sc=max(np.mean(np.abs(dx)),.0004*np.abs(last),.0001)
 f=np.zeros(76,np.float32);f[cat]=1;i=6
 for v in (float(n),sc/(np.abs(last)+1.),np.mean(y)/(np.abs(last)+1.),np.std(y)/sc,np.mean(dx==0),np.mean(np.abs(y[s:]-y[:-s]))/sc if n>s else 1):
    f[i]=v;i+=1
 for k in (4,h,2*h,4*h,8*h,n):
    z=(y[-min(n,k):]-last)/sc;b=np.diff(z);v=np.abs(b)
    for j in (z.mean(),z.std(),(z.max()-z.min()),np.median(b),np.mean(np.abs(b)),np.mean(b>0),np.mean(b<0),np.max(v)/(np.mean(v)+.001)):
        f[i]=j;i+=1
 for l in (1,2,3,4,s,s*2):
    if len(dx)>l+2:
        a=dx[l:];b=dx[:-l];f[i]=np.mean((a-a.mean())*(b-b.mean()))/(a.std()*b.std()+.0001)
    i+=1
 for k in (h,max(2,h//2),h*2):
    e=n-k
    if e>=4:
        ctx=y[max(0,e-3*h):e];t=y[e:e+min(h,k)]
        a=np.mean(ctx[-min(3,len(ctx)):]);b=np.mean(ctx[:min(3,len(ctx))]);slope=(a-b)/max(1,len(ctx)-3)
        e1=np.mean(np.abs(t-ctx[-1]))/sc;e2=np.mean(np.abs(t-np.median(ctx)))/sc
        f[i]=e2-e1;f[i+1]=np.mean(np.abs(t-ctx[-1]-slope*np.arange(1,len(t)+1)))/sc-e1;f[i+2]=np.mean(t-ctx[-1])/sc
    i+=3
 return np.arcsinh(f[:i])
@njit(cache=True,parallel=True)
def arrfeat(y,n,h,s,cat,off):
 st=n.cumsum()-n;F=np.zeros((len(n),75),np.float32)
 for k in prange(len(n)):F[k]=feature(y[st[k]:st[k]+n[k]-off],h,s,cat[k])
 return F
def gatefeatures(d,off):return arrfeat(d['y'].astype('float64'),d['lens'],d['h'],d['s'],d['cats'],off)
class Gating(nn.Module):
 def __init__(self,c):
    super().__init__();self.c=c;i,k,h=c['i'],c['k'],c['h'];w=c['w']
    self.register_buffer('mu',torch.zeros(i));self.register_buffer('sc',torch.ones(i));self.register_buffer('bias',torch.ones(k).log());self.register_buffer('t',torch.linspace(-.5,.5,h))
    self.m=nn.Sequential(nn.Linear(i,w),nn.Tanh(),nn.Dropout(.2),nn.Linear(w,k*2))
    nn.init.zeros_(self.m[-1].bias);nn.init.normal_(self.m[-1].weight,std=.003)
 def forward(self,f):
    x=((f-self.mu)/self.sc).clamp(-4,4)
    if self.training:x=x+torch.randn_like(x)*.09
    u=self.m(x);k=self.c['k'];logit=self.bias[None,:,None]+(u[:,:k,None]+self.t[None,None]*u[:,k:,None]).clamp(-4.5,4.5)
    return logit.softmax(1)
def getweights(d,m,dev,off=0):
 c,st=torch.load(m,weights_only=True,map_location=dev);net=Gating(c).to(dev);net.load_state_dict(st);net.eval()
 F=gatefeatures(d,off);res=[]
 with torch.no_grad():
    for x in torch.as_tensor(F,device=dev).split(1024):res.append(net(x).cpu().numpy())
 W=np.concatenate(res)
 return {name:W[:,i] for i,name in enumerate(c['names'])}
def fold(g,res,gate,pex):
 from analogs import overlay
 from cross import crossgate
 names=list(res);P=np.stack(list(res.values())).astype('float32');P=P*(1-gate)+pex*gate
 z=np.load('/tmp/research/'+g+'_analog.npz');P=overlay(P,z['pr'],z['cf'],z['det'],g)
 qa='/tmp/research/'+g+'_cross.npz';usecross=os.path.isfile(qa) and g!='WEEKLY'
 if usecross:
    z=np.load(qa);ii=z['idx'];wcr=crossgate(z['cf'],z['det'],g);P[:,ii]+=wcr*(z['pr']-P[:,ii])
 return names,P,usecross
def fit(g,save=True):
 from data import cached
 from evalmodels import evaluate,get
 from blend import candidates,solve
 torch.set_num_threads(1);torch.manual_seed(600);rng=np.random.RandomState(600);dev='cuda'
 d=cached(g);Y,sc=get(g);N,h=Y.shape;idx=np.random.RandomState(177).permutation(N);tr=idx[:N//2];te=idx[N//2:]
 res,gate,pex=candidates(g)
 if g=='QUARTERLY':res.pop('classic_ces',None)
 names,P,cross=fold(g,res,gate,pex)
 w=solve(P[:,tr],Y[tr],sc[tr],reg=.004);wg=np.array(w)
 F=gatefeatures(d,h)
 # select ensemble members on a few broad regimes, not just the overall mean
 for f in [6,7,10,14,18]:
    med=np.median(F[tr,f])
    for m in [F[tr,f]>med,F[tr,f]<=med]:
        if sum(m)<300 or sum(m)>.92*len(tr):continue
        sub=tr[m];ws=solve(P[:,sub],Y[sub],sc[sub],reg=.0045)
        wg=np.maximum(wg,.35*ws)
 k=max(6,min(13,N//500+6));i=np.where(wg>.020)[0]
 if len(i)>k:i=i[np.argsort(-wg[i])[:k]]
 # for small cohorts use simplicity prior
 if len(i)<3:i=np.argsort(-wg)[:3]
 names=[names[j] for j in i];P=P[i]
 w=solve(P[:,tr],Y[tr],sc[tr],reg=.0025);prior=.70*w+.30/len(w)
 c=dict(i=F.shape[1],k=len(i),h=h,w=(36 if N>3000 else 12),names=names)
 x=torch.as_tensor(F,device=dev);pred=torch.as_tensor(P.transpose(1,0,2).copy(),device=dev)
 tar=torch.tensor(Y,device=dev,dtype=torch.float32);asc=torch.tensor(1/np.where(sc>0,sc,np.inf),device=dev,dtype=torch.float32)[:,None];trt=torch.tensor(tr,device=dev);tet=torch.tensor(te,device=dev)
 net=Gating(c).to(dev);net.mu.copy_(x[trt].mean(0));net.sc.copy_(x[trt].std(0).clamp_min(.12));net.bias.copy_(torch.tensor(np.log(prior),device=dev))
 ema=copy.deepcopy(net);opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02,fused=True);pp=list(net.parameters());ep=list(ema.parameters())
 steps=1400 if N>3000 else 580;reg=.004 if N>3000 else .025
 for it in range(steps):
    rr=trt[torch.randint(len(trt),(320 if N>3000 else 128,),device=dev)]
    W=net(x[rr]);pr=(W*pred[rr]).sum(1)
    er=(pr-tar[rr]).abs();loss=.5*(200*er/(pr.abs()+tar[rr].abs()).clamp_min(.001)).mean()/14+.5*(er*asc[rr]).mean()/1.93
    loss+=reg*(W*(torch.log(W.clamp_min(.000001))-net.bias[None,:,None])).sum(1).mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    if it==steps*3//4:
        for par in opt.param_groups:par['lr']*=.35
    with torch.no_grad():torch._foreach_lerp_(ep,pp,max(.015,1/(it+1)))
 ema.eval()
 with torch.no_grad():W=np.concatenate([ema(z).cpu().numpy() for z in x.split(1024)])
 en=(W.transpose(1,0,2)*P).sum(0);old=np.einsum('m,mij->ij',w,P);ve=evaluate(Y[te],en[te],sc[te]);vo=evaluate(Y[te],old[te],sc[te])
 print(g,'global',vo.round(4),'gate',ve.round(4),'candidates',names,flush=True)
 if save:
    torch.save((c,ema.state_dict()),'models/'+g+'_gate2.pt');np.save('/tmp/research/gatepred2_'+g+'.npy',en);np.save('/tmp/research/rawgate_'+g+'.npy',sum(W[:,j]*res[key] for j,key in enumerate(names)))
 return {**{name:float(ww) for name,ww in zip(names,W.mean((0,2)))},'@gate':'models/'+g+'_gate2.pt','@analog':1,'@cross':int(cross)}
if __name__=='__main__':
 from blend import groups
 W={g:fit(g) for g in groups}
 json.dump(W,open('/tmp/research/gateweights2.json','w'),indent=1)
