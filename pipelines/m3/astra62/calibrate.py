from common import *
import numpy as np,torch,json
def make(rs,d,p,mode):
    X,P,Y,S,A,W=d
    n=len(rs);H=p.shape[1]
    freq=np.eye(4)[X[:,3].astype(int)];cat=np.eye(6)[X[:,4].astype(int)]
    # only scale-dependent signal shared across validation eras, with heavily shrunk group intercept
    l=np.log(np.maximum(10,np.nan_to_num(p,nan=5000)))-8.52
    lp=l.clip(-1.8,1.7)
    la=np.log(A)[:,None]-8.52
    y0=np.array([np.log(max(1.,r['y'][0])) for r in rs])[:,None]-8.52
    mean=np.array([np.log(max(1.,np.mean(r['y']))) for r in rs])[:,None]-8.52
    k=np.minimum(1.,np.arange(1,H+1)[None,:]/X[:,1:2]);sf=(.025+S)**.58
    # age and absolute level are continuous: avoid sharp rules near the data boundary.
    rep=lambda ar:np.broadcast_to(ar,(n,H))
    features=[lp, np.abs(lp)-.43, rep(la).clip(-1.8,1.6), rep(y0).clip(-2.2,1.6), rep(mean).clip(-2.,1.6),
              np.clip(lp-la,-.7,.7)*2.,rep((np.log(S[:,None])+2.3)*.36).clip(-1,1),rep(la*0+.34)]
    xs=np.stack(features,axis=2)
    enc=[xs*.65, (xs[:,:,:,None]*freq[:,None,None,:]).reshape(n,H,-1),xs*np.sqrt(k[:,:,None])*.65]
    if mode>0:
        enc += [(xs[:,:,:4,None]*cat[:,None,None,:]).reshape(n,H,-1)*.42,
            (lp[:,:,None,None]*freq[:,None,:,None]*cat[:,None,None,:]).reshape(n,H,-1)*.52]
    # later-horizon errors can grow with horizon, first step damped.
    return (np.concatenate(enc,axis=2)*sf[:,None,None]*(.25+.75*k**.65)[:,:,None]).astype(np.float32)
def apply(rs,d,p,st):
    x=make(rs,d,p,st['mode']);v=x@np.array(st['b'])
    return p*np.exp(np.clip(v,-.28,.28)*st.get('weight',1.))
def fit(xs,p,y,mask,reg):
    x=torch.tensor(xs[mask],device='cuda');mu=torch.tensor(np.log(np.maximum(1,np.nan_to_num(p[mask],nan=1.))),device='cuda',dtype=torch.float32);yt=torch.tensor(np.log(np.maximum(1,y[mask])),device='cuda',dtype=torch.float32)
    ok=yt.isfinite();yt=yt.nan_to_num();b=torch.zeros(x.shape[2],requires_grad=True,device='cuda')
    opt=torch.optim.Adam([b],lr=.014)
    for _ in range(160):
        delta=(x@b).clip(-.28,.28)
        er=(mu+delta-yt);el=200*torch.tanh(.5*(er.square()+1e-6).sqrt())
        loss=((el*ok).sum(1)/ok.sum(1)).mean()+reg*b.square().sum()
        opt.zero_grad();loss.backward();opt.step()
    return b.detach().cpu().numpy()
if __name__=='__main__':
    from dataset import data
    rs=load();N=len(rs);folds=[2,1,-1];ds=[data(rs,f,'val') for f in folds];base=[np.load(f'dev/stackp_{f}.npy') for f in folds];truths=[truth(rs,f) for f in folds];sp=np.random.default_rng(42).uniform(size=N)>=.65
    # compare temporal transfer and held-out series; score changes relative to uncalibrated forecast
    for mode in [0,1]:
        xf=[make(split(rs,f),d,p,mode) for f,d,p in zip(folds,ds,base)];X=np.concatenate(xf);P=np.concatenate(base);Y=np.concatenate(truths)
        for reg in [2.,.5,.12]:
            for src in [np.arange(3*N)<N,np.tile(~sp,3),np.full(3*N,True)]:
                b=fit(X,P,Y,src,reg)
                st={'b':b.tolist(),'mode':mode};out=[]
                for p,f,x,y in zip(base,folds,xf,truths):
                    pred=p*np.exp(np.clip(x@b,-.28,.28))
                    err=smape(pred,y)-smape(p,y)
                    out.append([round(err.mean(),4),round(err[sp].mean(),4)])
                print(mode,reg,src.sum(),out,flush=True)
                if src.all():json.dump(st,open(f'dev/calib{mode}_{reg}.json','w'))
