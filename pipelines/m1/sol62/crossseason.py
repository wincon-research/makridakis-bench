import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,sys
import numpy as np
from scipy.linalg import null_space
from sklearn.mixture import GaussianMixture
from numba import njit
from core import H,mad,med,std,avg,linear

@njit(cache=True)
def estimate(y,m):
    n=len(y)
    z=np.log(np.maximum(y,1e-12)); z-=med(z)
    if n<3:
        return np.zeros(m),np.ones(m),0.,0.
    mt=np.arange(n)%m
    ll,bb,er,err=linear(z,True)
    a=np.zeros(n); v=np.zeros(n)
    cs=np.zeros(n+1); cs[1:]=np.cumsum(z)
    k=min(n,m)
    for i in range(n):
        l=min(max(0,i-k//2),n-k)
        l2=min(max(0,l-k),n-k)
        l3=min(max(0,l+k),n-k)
        slope=bb
        if l3>l2+max(1,k//3):slope=.82*(cs[l3+k]-cs[l3]-cs[l2+k]+cs[l2])/k/(l3-l2)+.18*bb
        a[i]=(cs[l+k]-cs[l])/k+slope*(i-(2*l+k-1)*.5)
    rr=z-a
    d=np.diff(z)
    dmd=mad(d)
    rm=mad(rr)
    rm2=std(np.clip(rr,-max(.04,3.*rm),max(.04,3.*rm)))
    q=np.zeros(m)
    v=np.zeros(m)
    for j in range(m):
        xx=rr[j::m][-8:]
        nl=len(xx)
        if nl==0:
            v[j]=max(.23,4.*rm)**2;continue
        dd=mad(xx); mid=med(xx)
        w=.84**np.arange(nl)[::-1]
        wl=np.exp(-np.clip(xx-mid,-2.,2.)*.30)
        xx=mid+np.clip(xx-mid,-max(.025,2.7*dd),max(.025,2.7*dd))
        q[j]=(xx*w*wl).sum()/(w*wl).sum()
        v[j]=np.square(.42*max(rm2*.5,dmd*.28)+.29*std(xx)+.29*dd+.013)/max(.3,w.sum()-.3)
        if nl==1:v[j]+=(.55*rm2)**2+.001
    q-=avg(q)
    # Averaging across phases prevents trend offsets from affecting the model.
    return q,v,rm2,dmd

def _basis(m):
    return null_space(np.ones((1,m)))

def _norm(y,m):
    d=np.abs(y)
    return np.log(np.maximum(d,1e-8))

def estimate_batch(records,d):
    fs=d['meta'][:,5].astype(int)
    ca=d['meta'][:,6].astype(int)
    ix=d['meta'][:,0].astype(int)
    lengths=d['meta'][:,1].astype(int)
    ms=d['meta'][:,4].astype(int)
    mu=np.zeros((len(fs),12)); sig=np.zeros_like(mu)
    vol=np.zeros(len(fs))
    for j,k in enumerate(ix):
        m=ms[j]; z=np.asarray(records[k]['y'][:lengths[j]],dtype=float)
        if m<2 or (z<=0).any(): continue
        a,b,c,dd=estimate(z,m)
        mu[j,:m]=a;sig[j,:m]=b;vol[j]=c
    return mu,sig,vol

def adjustment(records,d,variant=0):
    mu,vari,vol=estimate_batch(records,d)
    f=d['meta'][:,5].astype(int); m0=d['meta'][:,4].astype(int)
    cats=d['meta'][:,6].astype(int); k0=d['meta'][:,1].astype(int)
    T=np.zeros((len(f),H,6))
    for m in sorted(set(m0)):
        if m<=1 or m>12: continue
        ii=np.where(m0==m)[0]
        available=(k0[ii]>=m*2)
        r=mu[ii,:m]; sig=vari[ii,:m]
        vals=r[available]
        grp=cats[ii]; gr0=grp[available]
        scale=np.sqrt(np.mean(r*r,1))
        old=d['G'][ii,:,4]
        basis=_basis(m)
        x=r@basis
        xa=vals@basis
        if len(vals)<8: continue
        s0=np.clip(np.median(scale[available]),.032,.15)
        # A data-only empirical prior over phase profiles, with group-specific
        # means and component frequencies. Gaussian mixture incorporates both
        # smooth seasonality and concentrated single-phase peaks/dips.
        for vi in range(3):
            if vi==0:
                num=1; cond=True
            elif vi==1:
                num=min(5,len(vals)//12); cond=True
            else:
                num=min(8,len(vals)//12); cond=True
            vals_h=vals.copy()
            norms=np.sqrt(np.mean(vals_h**2,axis=1))
            fac=np.minimum(1.,(np.quantile(norms,.91)+.10)/np.maximum(.01,norms))
            x2=vals_h*fac[:,None]@basis
            mix=GaussianMixture(n_components=max(1,num),covariance_type='full',n_init=3,
                       reg_covar=.00018 if vi else .00027,random_state=349+vi)
            mix.fit(x2)
            cprob=mix.predict_proba(x2)
            priors=[];loc=[]
            for c in range(9):
                yes=gr0==c
                pr=(cprob[yes].sum(0)+10.*mix.weights_)/(yes.sum()+10.)
                if vi==0:
                    mm=(x2[yes].sum(0)+8.*mix.means_[0])/(yes.sum()+8.)
                    loc.append(mm[None,:])
                else:
                    means=[]
                    for g in range(num):
                        w=cprob[yes,g]
                        means.append((np.sum(w[:,None]*x2[yes],axis=0)+16.*mix.means_[g])/(w.sum()+16.))
                    loc.append(np.asarray(means))
                priors.append(pr)
            for a,j in enumerate(ii):
                vv=sig[a]+.00025
                cov=(basis.T*vv)@basis
                # Relative variance of sparse phase estimates is clipped upward;
                # high volatility suppresses reliance on raw phase estimates.
                if k0[j]<m:cov+=np.eye(m-1)*max(.028**2,vol[j]**2)
                cov*=1.12 if vi==0 else 1.34 if vi==1 else 1.0
                pr=np.array(priors[grp[a]])
                ms=loc[grp[a]]
                slots=[]; logprob=[]
                for g in range(num):
                    sigmix=mix.covariances_[g]
                    VC=sigmix+cov
                    zero=x[a]-ms[g]
                    projection=np.linalg.solve(VC,zero)
                    dp=projection@zero
                    lod=np.linalg.slogdet(VC)[1]
                    logprob.append(np.log(pr[g]+1e-9)-.5*lod-.5*(m+2)*np.log1p(dp/4.))
                    bl=ms[g]+sigmix@projection
                    mx=np.clip(vol[j]*1.75+.10,.060,1.70)
                    ss=(bl@basis.T).clip(-mx,mx)
                    slots.append(ss-ss.mean())
                lp=np.array(logprob); w=np.exp(lp-lp.max()); w=w/w.sum()
                prof=w@np.array(slots)
                proj=prof[(k0[j]+np.arange(H))%m]
                raw=r[a,(k0[j]+np.arange(H))%m]
                T[j,:,vi]=proj-old[a]
                T[j,:,3+vi]=proj-.62*old[a]-.38*raw
    return T.astype(np.float32)

if __name__=='__main__':
    from data import read,split,unpack,metrics
    from adapt import input_with_adapt
    R=read()
    with np.load('/tmp/research/data.npz') as f:d={k:f[k] for k in ('meta','F','G','S','Y','B')}
    F=d['meta'][:,5].astype(int)
    for fold in [float(w) for w in sys.argv[1].split(',')]:
        _,v=split(d,fold)
        ii=np.where(v.any(1))[0]
        show={k:x[ii] for k,x in d.items()}
        adj=adjustment(R,show)
        np.savez_compressed(f'/tmp/research/season_{fold:g}.npz',i=ii,adj=adj)
        print('done season',fold,flush=True)
