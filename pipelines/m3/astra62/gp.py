import torch, numpy as np
import json,sys,time
from scipy.stats import qmc
from common import *
def kernel(m,N,K=512,seed=7):
    # Stationary covariance of increments. Mix measurement, transitory, persistent and seasonal processes.
    r=qmc.Sobol(13,scramble=True,seed=seed).random_base2(int(np.log2(K)))
    t=np.arange(N+2)[None,:]
    def dif(cov):return 2*cov[:,:-1]-cov[:,1:]-cov[:,np.abs(np.arange(N+1)-1)]
    def power(j,minv,maxv,prob=.15):return (10**(minv+(maxv-minv)*r[:,j:j+1]))*(r[:,j:j+1]>prob)
    white=np.ones((K,1))*(t==0)
    # increments of stationary measurement/disturbance component and persistent level movement
    meas=power(0,-2.,2.0,.06)
    # sustained trend (random slope around zero) + stochastic damped local growth
    glob=power(1,-3.6,.95,.22)
    sl=power(2,-2.5,1.9,.18);sr=1-10**(-.16-2.3*r[:,3:4])
    local=np.where(r[:,4:5]<.90,sr**t,(1+t*(1-sr))*np.exp(-t*(1-sr)))
    # time-limited shocks with range of smoothness / mean reversion times
    amp=power(5,-2.4,2.4,.22);tau=10**(-.15+1.85*r[:,6:7])
    tr=t/tau
    short=np.where(r[:,7:8]<.5,np.exp(-tr),(1+tr)*np.exp(-tr))
    # cyclic component; broad time scale distribution. Allows softly recurring macro cycles
    period=2.05*20**r[:,9:10];decay=.45+3*r[:,10:11]
    osc=power(8,-2.5,1.5,.62)*np.cos(2*np.pi*t/period)*np.exp(-t/(period*decay))
    cov=white[:,:-1]+meas*dif(white)+glob+sl*local[:,:-1]+amp*dif(short)+dif(osc)
    seaamp=power(11,-2.6,3.,.15)
    if m>1:
        seas=(t%m==0)*(1.-10**(-3*r[:,12:13]-.2))**(t/m)
        cov+=seaamp*dif(seas)
    cov/=cov[:,:1]
    params=np.column_stack([np.log1p(val[:,0]) for val in [meas,glob,sl,1/(1-sr),amp,tau,seaamp]]+[r[:,7],r[:,8],r[:,9],r[:,10],r[:,12]])
    return cov[:,:N],params
def mats(m,N,K,dev):
    cov,param=kernel(m,N,K)
    t=torch.arange(N,device=dev)
    cov=torch.tensor(cov,dtype=torch.float64,device=dev)[:,(t[:,None]-t).abs()]
    L=torch.linalg.cholesky(cov)
    invL=torch.linalg.solve_triangular(L,torch.eye(N,dtype=L.dtype,device=dev).expand(K,-1,-1),upper=False)
    return L.float(),invL.float(),np.log(np.diagonal(L.cpu().numpy(),axis1=1,axis2=2)).copy(),param
def posterior_batch(y,L,invL,logd,h,temp=[.18,.48,1.],decays=[1000.,18.],K=512):
    # y shape (B,n) normalized level data; output shape (B,candidates,h)
    b,n=y.shape;n=n-1
    dx=torch.diff(y,dim=1);innov=invL[:,:n,:n]@dx.T  # K,n,B
    pred=(L[:,n:n+h,:n]@innov).cumsum(1) # K,h,B
    logd=logd[:,:n];outs=[]
    for decay in decays:
        w=torch.exp(torch.arange(-n+1,1,device=y.device)/decay)
        for norm in [1.,2.]:
            e=innov.abs() if norm==1 else innov.square()
            mse=(e*w[None,:,None]).sum(1)/w.sum()
            ll=-(mse.clamp_min(1.e-13).log()*(w.sum()/norm)+(logd*w).sum(1)[:,None])
            for temp_ in temp:
                weights=(ll*temp_).softmax(0)
                out=(pred*weights[:,None,:]).sum(0).T
                outs.append(out)
    return torch.stack(outs,1)
def gp_predict(rs,K=512,dev='cuda',want=None):
    torch.set_num_threads(1)
    pp=np.full((len(rs),24,max(r['horizon'] for r in rs)),np.nan,dtype=np.float32)
    for m,h in set((r['season_length'],r['horizon']) for r in rs):
        ix=[i for i,r in enumerate(rs) if r['season_length']==m and r['horizon']==h]
        ns=np.array([min(len(rs[i]['y']),180) for i in ix])
        L,invL,logd,_=mats(m,int(ns.max())+h,K,dev);logd=torch.tensor(logd,dtype=torch.float32,device=dev)
        for n in np.unique(ns):
            ids=np.array(ix)[ns==n]
            for ids1 in np.array_split(ids,max(1,len(ids)//160)):
                Y=np.stack([r['y'][-n:] for r in (rs[i] for i in ids1)])
                z=torch.tensor(Y,device=dev,dtype=torch.float32)
                anc=z[:,-1:].abs().clamp_min(1e-4);z=z/anc
                if n<2:pp[ids1,:,:h]=Y[:,-1,None,None];continue
                pps=[]
                for raw in [0,1]:
                    v=z if raw else torch.asinh(z/.075)
                    preds=v[:,-1:,None]+posterior_batch(v,L,invL,logd,h)
                    phat=preds if raw else torch.sinh(preds.clip(-6.5,6.5))*.075
                    pps.append((anc[:,:,None]*phat).cpu().numpy())
                pp[ids1,:,:h]=np.concatenate(pps,axis=1)
    return pp
if __name__=='__main__':
    rs=load();fold=int(sys.argv[1]);pp=gp_predict(split(rs,fold),int(sys.argv[2]) if len(sys.argv)>2 else 512)
    np.save(f'dev/gps_{fold}.npy',pp)
    for i in range(24):print(i,scores(rs,pp[:,i],fold))
