from experts import decomp,slope
from numba import njit
import torch,torch.nn as nn,torch.nn.functional as F
from dataset import *
from gpnet import reform
import sys,time,json
@njit(cache=True)
def matrix(Y,T,m,h):
    nr,N=Y.shape
    Z=np.zeros((nr,N));seas=np.empty((nr,h));Sig=np.zeros(nr)
    for i in range(nr):
        y=Y[i,-T[i]:];n=len(y)
        a=max(1e-4,abs(y[-1]));z=np.arcsinh(y/(a*.075))
        s,_,_=decomp(z,m);z-=s[np.arange(n)%m];seas[i]=s[(n+np.arange(h))%m]-s[(n-1)%m]
        sig=max(.015,np.std(z)/3,np.mean(np.abs(np.diff(z))) if n>1 else .03)
        Sig[i]=sig;z=(z-z[-1])/sig
        Z[i,-n:]=z;Z[i,:-n]=z[0]
    return Z,seas,Sig
@njit(cache=True)
def normalized_lag(Z,T,lag,window):
    nr,N=Z.shape;F=np.zeros((nr,window))
    for i in range(nr):
        w=min(T[i]-lag,window)
        if w<2:continue
        d=Z[i,-w:].copy()
        if lag>0:d-=Z[i,-w-lag:-lag]
        d-=d.mean();d=np.clip(d,-2.8*np.std(d)-.001,2.8*np.std(d)+.001)
        F[i,-w:]=d/(np.sqrt(np.dot(d,d))+.001)
    return F
@njit(cache=True)
def curves(z,h):
    n=len(z);k=np.arange(1,h+1)
    dc=np.diff(z);s=np.mean(dc**2)+1e-9 if n>=2 else .01
    a=min(.98,max(.17,1+1.7*np.mean(dc[1:]*dc[:-1])/s)) if n>=3 else .65
    lv=z[0];holt=z[0];b=slope(z[:min(n,h)])
    for i in range(1,n):
        lv+=a*(z[i]-lv)
        e=z[i]-holt-.92*b;holt+=.92*b+a*e;b=.92*b+.2*a*e
    sl=slope(z);rsl=slope(z[-min(n,max(5,h*2)):])
    p=np.zeros((h,5));p[:,0]=lv;p[:,1]=lv+.55*sl*k
    p[:,2]=holt+b*np.cumsum(.94**k)
    p[:,3]=lv+rsl*np.cumsum(.94**k)
    p[:,4]=lv*.4+.6*np.mean(z[-min(n,2*h):])
    return p
@njit(cache=True)
def peer_curve(Z,Sig,T,I,V,seas,h,sc):
    ns=len(T);nx=14;npr=10
    P=np.zeros((ns,h,npr),np.float32);X=np.zeros((ns,nx),np.float32)
    for i in range(ns):
        n=T[i];zz=Z[i,-n:];target=zz
        w=V[i].copy()
        # rescale comp to target historical volatility
        w/=max(.00000001,w.sum())
        state=np.zeros(n)
        for jj in range(len(w)):state+=Z[I[i,jj],-n:]*w[jj]
        v=np.var(state);beta1=np.mean((state-np.mean(state))*(zz-np.mean(zz)))/(v+.08)
        sd=np.diff(state);dd=np.diff(zz)
        beta2=np.mean((sd-np.mean(sd))*(dd-np.mean(dd)))/(np.var(sd)+.06) if n>=3 else 0.
        bl=max(-2.,min(3.,.45*beta1+.55*beta2))
        # consider aggregate movement even with weak observed correlation; gate may ignore
        if bl>=0:bl=max(.35,bl)
        fac=state*bl;res=target-fac
        ff=curves(fac,h);rf=curves(res,h);k=np.arange(1,h+1)
        ex=np.empty((h,npr));fcast=.25*ff[:,1]+.4*ff[:,2]+.35*ff[:,3]
        ex[:,0]=fcast+rf[:,0]
        ex[:,1]=ff[:,1]+rf[:,1]
        ex[:,2]=ff[:,2]+rf[:,2]
        ex[:,3]=fcast+rf[:,4]
        ex[:,4]=fcast+rf[:,0]*(.91**k)+np.median(res)*(1-.91**k)
        ex[:,5]=ff[:,3]+rf[:,0]
        ex[:,6]=ff[:,0]+rf[:,2]
        ex[:,7]=ff[:,1]+rf[:,3]
        # direct peer growth analog and liquidation of transient gap
        ex[:,8]=ff[:,3]*.6+ff[:,1]*.4+rf[:,0]*(.8**k)+np.mean(res[-min(n,2*h):])*(1-.8**k)
        ex[:,9]=ff[:,1]+np.median(res[-min(n,h):])
        P[i]=(ex*Sig[i]+seas[i].reshape(-1,1))
        X[i]=np.array([beta1,beta2,np.std(res)/(np.std(target)+.01),np.std(fac),np.mean(res),np.mean(res[-min(h,n):]),slope(res)*h,slope(fac)*h,np.mean(sd),np.std(sd),np.std(dd),fcast[-1],1/(.01+(w*w).sum()), Sig[i]/sc[i]])
    return P,X
def node_features(records,d,kind,dev='cuda'):
    torch.set_num_threads(1)
    rs=reform(records,kind)
    X,P,Y,S,A,W=d
    pos={};offset=0
    for i,r in enumerate(rs):
        n=len(r['y'])
        if kind=='val':pos[(i,0)]=i
        else:
            for b in range(n-1,0,-1):
                if b%2==1 and n-b>=3:pos[(i,b)]=offset;offset+=1
    assert kind=='val' or offset==len(X)
    XO=np.zeros((len(X),32),np.float32);PO=np.zeros((len(X),18,20),np.float32)
    for freq in set(r['frequency'] for r in rs):
        ss=[i for i,r in enumerate(rs) if r['frequency']==freq]
        for b in [0] if kind=='val' else range(1,max(len(rs[i]['y']) for i in ss)-2,2):
            ids=[i for i in ss if (i,b) in pos]; nr=len(ids)
            if not ids:continue
            ix=np.array([pos[(i,b)] for i in ids]);T=np.array([min(150,len(rs[i]['y'])-b) for i in ids]);N=T.max()
            rr=rs[ids[0]];h,m=rr['horizon'],rr['season_length'];cat=np.array([rs[i]['category'] for i in ids])
            ys=np.zeros((nr,N))
            for j,i in enumerate(ids):
                y=rs[i]['y'];y=y[len(y)-b-T[j]:len(y)-b];ys[j,-T[j]:]=y
            Z,seas,sig=matrix(ys,T,m,h)
            tens=lambda x:torch.as_tensor(x,device=dev,dtype=torch.float32)
            c1=tens(normalized_lag(Z,T,1,min(N,4*h)));c1=c1@c1.T
            c2=tens(normalized_lag(Z,T,min(max(2,h//3),N-1),min(N,4*h)));c2=c2@c2.T
            c3=tens(normalized_lag(Z,T,0,min(N,4*h)));c3=c3@c3.T
            cnt=tens(T);dff=(cnt[:,None]-cnt).abs()
            cc=tens(cat[:,None]==cat);ssim=tens(np.log(sig));sim=(ssim[:,None]-ssim).abs().clamp_max(4.)
            d1=.42*c1+.29*c2+.12*c3+.09*cc+.07*torch.exp(-dff/4)-.023*sim
            d2=.09*c1+.07*c2+.08*c3+.46*cc+.23*torch.exp(-dff/3)-.06*sim
            for j,(simil,k,temp) in enumerate([(d1,16,.12),(d2,42,.13)]):
                simil.fill_diagonal_(-5)
                v,I=torch.topk(simil,min(max(1,nr-1),k),dim=1)
                V=torch.exp((v-v.max(1,keepdim=True)[0])/temp)
                pr,fx=peer_curve(Z,sig,T,I.cpu().numpy(),V.cpu().numpy().astype(float),seas,h,S[ix])
                PO[ix,:h,10*j:10*(j+1)]=pr;XO[ix,16*j:16*j+14]=fx;XO[ix,16*j+14]=v[:,0].cpu().numpy();XO[ix,16*j+15]=v.mean(1).cpu().numpy()
    return XO,PO
class PeerNet(nn.Module):
 def __init__(self,D,K,w=64,drop=.3,res=.25,abslevel=1):
    super().__init__();self.res=res;self.abslevel=abslevel; self.K=K
    self.register_buffer('mu',torch.zeros(D));self.register_buffer('std',torch.ones(D))
    self.net=nn.Sequential(nn.Linear(D+10,w),nn.LayerNorm(w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,w),nn.SiLU(),nn.Dropout(drop),nn.Linear(w,K+3))
    nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,X,P):
    x=((X-self.mu)/self.std).clip(-5,5)
    if not self.abslevel:x[:,81]=0
    c=torch.cat([F.one_hot(X[:,3].long(),4),F.one_hot(X[:,4].long(),6)],1)
    z=self.net(torch.cat([x,c],1));w=z[:,:self.K].softmax(1);b=(w[:,None,:]*P).sum(2);t=(torch.arange(1,19,device=X.device)/X[:,1:2]).clamp_max(1)
    of=self.res*(z[:,-3:-2]+z[:,-2:-1]*t+z[:,-1:]*torch.sqrt(t))
    return b+of,of
def format1(d,fe,dev):
    X,P,Y,S,A,W=d;Ex,Ep=fe
    return [torch.as_tensor(x,dtype=torch.float32,device=dev) for x in (np.concatenate([X,Ex],axis=1),np.concatenate([P,Ep],axis=2).__truediv__(S[:,None,None]).clip(-16,16),Y/S[:,None],S,A,W)]
def calc(rs,fold,kind):
    dev='cuda';d=data(rs,fold,kind)
    cache=f'/work/large/peer_{fold}_{kind}.npz'
    if os.path.exists(cache):ff=tuple(np.load(cache).values())
    else:
        ff=node_features(split(rs,fold),d,kind,dev);os.makedirs('/work/large',exist_ok=True);np.savez(cache,*ff)
    return format1(d,ff,dev)
def infer(net,vd):
    net.eval()
    with torch.no_grad():
        x,p,y,s,a,w=vd
        z=torch.cat([net(x[i:i+512],p[i:i+512])[0] for i in range(0,len(x),512)])
        return (torch.sinh((z*s[:,None]+x[:,82,None]).clip(-6.5,6.5))*.075*a[:,None]).cpu().numpy()
def train(fold,tag,seed=73,steps=1900,drop=.3,abslevel=1,res=.3,reverse=.17,aug=.25,w=64):
    rs=load();vs=split(rs,fold);dev='cuda';torch.manual_seed(seed);torch.set_num_threads(1)
    td=[];weight=[]
    for k,fw in [('tr',1),('agg',aug),('rev',reverse)]:
        if fw>0:
            d=calc(rs,fold,k);td.append(d);weight.append(d[-1]**1.2*fw)
    x,p,y,s,a,W=[torch.cat(q) for q in zip(*td)];weight=torch.cat(weight);del td
    vd=calc(rs,fold,'val');cfg=dict(D=x.shape[1],K=p.shape[2],w=w,drop=drop,abslevel=abslevel,res=res)
    net=PeerNet(**cfg).to(dev);nnx=x[::5].cpu().numpy();net.mu.copy_(torch.tensor(np.median(nnx,0)));net.std.copy_(torch.tensor(np.maximum(np.quantile(nnx,.85,axis=0)-np.quantile(nnx,.15,axis=0),.5*np.std(nnx,axis=0)).clip(.0001,None)))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02);sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0013,total_steps=steps,pct_start=.07)
    mask=y.isfinite();yt=y.nan_to_num().clip(-30,30);idx=torch.multinomial(weight,steps*512,replacement=True).reshape(steps,512)
    for it,I in enumerate(idx,1):
        net.train();v,of=net(x[I],p[I]);er=((v-yt[I])**2+.04**2).sqrt()
        loss=((er*mask[I]).sum(1)/mask[I].sum(1).clamp_min(1)*s[I]**.35).mean()+.003*of.abs().mean()
        opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sched.step()
        if it in [steps//3,steps*2//3,steps]:
            v=infer(net,vd)
            print(tag,it,scores(rs,v,fold) if fold else '',flush=True)
            if fold:np.save(f'dev/{tag}_{fold}_{it}.npy',v)
            if it==steps:torch.save({'config':cfg,'state':net.cpu().state_dict()},f'models/{tag}_{fold}.pt')
def peer_predict(rs,d,paths,dev='cuda'):
    vd=format1(d,node_features(rs,d,'val',dev),dev);pred=[]
    for path in paths:
        st=torch.load(path,map_location=dev);net=PeerNet(**st['config']).to(dev);net.load_state_dict(st['state']);pred.append(infer(net,vd))
    return np.mean(pred,axis=0)
if __name__=='__main__':train(int(sys.argv[1]),sys.argv[2],**(json.loads(sys.argv[3]) if len(sys.argv)>3 else {}))
