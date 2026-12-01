import numpy as np,torch,json,sys
from common import *
import pathlib
NAMES=['gate','gp','tab','boost','stats','locbig','locnear','mem','error','ridge','peer','level','trend']
PRIOR=np.array([.16,.17,.13,.07,.14,.1,.065,.055,.04,.04,.025,.02,.025]);PRIOR/=PRIOR.sum()
def trendmodels(d):
    X,P,Y,S,A,W=d
    f=lambda js:np.sinh((X[:,82,None]+P[:,:,js].mean(2)).clip(-6.4,6.4))*A[:,None]*.075
    return f([3,25]),f([6,26,7,34,29])
def blend_features(rs,d):
    x=d[0];freq=np.eye(4)[x[:,3].astype(int)];cat=np.eye(6)[x[:,4].astype(int)]
    vol=np.clip((np.log(d[3])+2.3)*.65,-2,2);sea=x[:,5]-.5;n=x[:,0];logy=np.clip(x[:,81]-8.53,-1.8,1.8)
    sl=np.clip(x[:,15+38]*x[:,1]/d[3],-4,4)/2.
    rec=np.clip(x[:,17+38]*x[:,1]/d[3],-4,4)/2.;init=np.log(np.array([max(1e-4,abs(r['y'][0])) for r in rs]))
    take=np.column_stack([vol,sea,np.clip(np.log(n/x[:,1])-.8,-1.8,2),logy,sl,rec,np.clip(x[:,81]-init,-2.,2.)*.6,x[:,18+38]-.65,abs(sl)-.6])
    a=np.column_stack([np.ones(len(x)),freq,cat*.7,(freq[:,:,None]*cat[:,None,:]).reshape(len(x),-1)*.7,take*.7,(freq[:,:,None]*take[:,None,:]).reshape(len(x),-1)*.48])
    return a.astype(np.float32)
def val_data(rs,fold):
    from dataset import data
    d=data(rs,fold,'val');vs=split(rs,fold);q=blend_features(vs,d);lev,tr=trendmodels(d)
    pp=lambda n,k=None:np.load('dev/'+n+'_'+str(fold)+(('_'+str(k)) if k is not None else '')+'.npy')
    def optional(n,k,fallback):
        try:return pp(n,k)
        except FileNotFoundError:return fallback
    g=pp('gateL',1500);gp=pp('gpL',1100);pa=pp('panel')
    g=(.40*g+.35*optional('gateC',1400,g)+.25*optional('gateD',1800,g))
    gp=.5*gp+.4*optional('gpC',900,gp)+.1*(pp('gpB',850) if fold!=-1 else gp)
    ar=[g,gp,pp('tabL',400),pp('b2B',360),(pp('dot')+pp('damped'))*.5,pp('loc2k1200r0.018'),pp('loc2k260r0.095'),pp('memB',430),pp('errL',1700),.5*(pa[:,25]+pa[:,26]),pp('peerL',1900),lev,tr]
    return q,np.stack(ar,axis=2),truth(rs,fold),d[3],d[4],np.array([r['horizon'] for r in rs])
def prep(q,p,yt,scale,anc,h,dev):
    # winsorize extreme individual experts relative to other models
    p=np.nan_to_num(p,nan=0.).clip(min=1.e-4)
    lr=np.log(p/anc[:,None,None]).clip(-3.,3.)
    mid=np.median(lr[:,:,:11],axis=2);disp=np.median(abs(lr[:,:,:11]-mid[:,:,None]),axis=2)
    bound=(.45*scale[:,None]+disp*4.8+.02).clip(.045,1.3)
    lr=np.clip(lr,(mid-bound)[:,:,None],(mid+bound)[:,:,None])
    err=np.log(np.maximum(1e-4,yt)/anc[:,None]);mask=np.isfinite(err)
    t=np.minimum(1.,np.arange(1,1+yt.shape[1])[None,:]/h[:,None])
    return [torch.tensor(a,dtype=torch.float32,device=dev) for a in (q,lr,np.nan_to_num(err),mask,scale,t)]
def formula(dat,B,bias,restr,geo):
    x,lr,_,_,scale,t=dat
    w=(x@B+torch.as_tensor(np.log(PRIOR),device=x.device,dtype=x.dtype)).softmax(1)
    l1=(lr*w[:,None,:]).sum(2)
    if geo<1:l1=l1*geo+(1-geo)*torch.log((lr.exp()*w[:,None,:]).sum(2))
    if restr:
        # limited conditional calibration in units of recent variability
        cc=torch.tanh(x@bias)
        l1+=restr*scale[:,None]*(cc[:,:1]+(t.sqrt()-.45)*cc[:,1:2])
    return l1,w
def fit_stack(dataset,mask,lam=.09,restr=0.,geo=.75,steps=190):
    device='cuda';torch.manual_seed(88);torch.set_num_threads(1)
    dat=prep(*dataset,device);dat=[x[mask] for x in dat];x,lr,yt,ok,scale,t=dat
    B=torch.zeros((x.shape[1],len(PRIOR)),device=device,requires_grad=True);bias=torch.zeros((x.shape[1],2),device=device,requires_grad=True)
    opt=torch.optim.Adam([B,bias],lr=.055)
    for j in range(steps):
        mu,_=formula(dat,B,bias,restr,geo);err=(mu-yt)
        dev=((err.square()+2.5e-6).sqrt()*.5).tanh()*200
        obj=((dev*ok).sum(1)/ok.sum(1).clamp_min(1)).mean()
        loss=obj+lam*B.square().sum()/B.shape[1]+(.70 if restr else .1)*bias.square().sum()
        opt.zero_grad();loss.backward();opt.step()
    return {'B':B.detach().cpu().numpy().tolist(),'bias':bias.detach().cpu().numpy().tolist(),'restr':restr,'geo':geo}
def stacked(dataset,params):
    dat=prep(*dataset,'cpu')
    mu,w=formula(dat,torch.tensor(params['B']),torch.tensor(params['bias']),params['restr'],params['geo'])
    return dataset[4][:,None]*np.exp(mu.detach().numpy()),w.detach().numpy()
def validate():
    rs=load();folds=[2,1,-1];dl=[val_data(rs,f) for f in folds];sets=[np.concatenate([d[i] for d in dl]) for i in range(len(dl[0]))]
    N=len(rs);ids=np.arange(len(sets[0]));rg=np.random.default_rng(42);sp=rg.uniform(size=N)
    for lam in [.045,.16,.48]:
        for restr in [0.,.18]:
            O=[]
            for learn in [(ids<N),np.tile(sp<.65,3)]:
                st=fit_stack(sets,learn,lam,restr=restr)
                for f,d in zip(folds,dl):
                    p,w=stacked(d,st);err=smape(p,d[2])
                    O.append(err.mean() if np.sum(learn)==N else err[sp>=.65].mean())
            print(lam,restr,np.round(O,4),flush=True)
    for lam,restr in [(.16,0.),(.16,.15),(.045,0.)]:
        st=fit_stack(sets,np.ones(len(ids),bool),lam,restr=restr)
        with open(f'dev/stack{lam}_{restr}.json','w') as f:json.dump(st,f)
        for fold,d in zip(folds,dl):
            p,w=stacked(d,st)
            print('fit',lam,restr,fold,scores(rs,p,fold),dict(zip(NAMES,np.round(w.mean(0),3))),flush=True)
if __name__=='__main__':validate()
