from common import *
from gate import analog_weights
import numpy as np
from numba import njit,prange

def choose_part(p,d,ids,ps,dist,length,avail,dis,cf,cut=0):
    H=d[2][ids]; G=d[4][ids]
    obs_hist=d[1][ids]-cut*H
    st=np.arange(p.shape[1])[None,:]
    pp,cd,cl,ca=cf
    ws=analog_weights(dist,length,G,dis,{})
    wt0=np.interp(cd,[0.,.045,.070,.084,.102,.118,.135,.15],[.997,.997,.994,.96,.72,.25,.065,0.])
    wt1=np.interp(cd,[0.,.035,.053,.075,.10,.13,.156,.18],[.996,.996,.975,.90,.74,.42,.12,0.])
    fw=np.where(G==0,wt0,wt1)
    w=np.column_stack([ws,fw])
    a=np.column_stack([avail,ca]); ds=np.column_stack([dist,cd])
    v=np.concatenate([ps,pp[:,None,:]],1)
    fscore=np.max((st[:,None,:]<a[:,:,None])*w[:,:,None],1)
    lr=(a>0)&(a<H[:,None])&(ds<.118)&((a>=2)|(ds<.062))&(obs_hist[:,None]>=8)
    ww=np.where(lr,w,0.)*np.power(np.maximum(0.03,a/H[:,None]),.21)
    k=ww.argmax(1)
    i=np.arange(len(p))
    N=a[i,k]
    Q=w[i,k]
    ok=(ww[i,k]>.53)&(fscore[i,np.minimum(H-1,N)]<.8)
    t=np.flatnonzero(ok)
    A=N[t]
    U=Q[t]
    PRE=v[t,k[t],:]
    um=np.where(U>.91,U,.86*U)
    X=np.where(st<A[:,None],(1-um[:,None])*p[t]+um[:,None]*PRE,0.)
    trust=U[:,None]*(st>=A[:,None])*(st<H[t,None])*(1.-fscore[t])
    trust*=np.exp(-.22*(st-A[:,None]).clip(min=0)/H[t,None])
    return t,A,X,trust

@njit(cache=True,parallel=True)
def add_data(Y,N,H,ids,k,append,cut):
    w=Y.shape[1]
    Ny=np.zeros((len(ids),w),np.float32)
    Nn=np.zeros(len(ids),np.int32)
    for j in prange(len(ids)):
        i=ids[j]
        e=w-cut*H[i]
        fl=k[j]
        ll=min(w-fl,e,N[i]-cut*H[i])
        Ny[j,w-fl-ll:w-fl]=Y[i,e-ll:e]
        Ny[j,w-fl:]=append[j,:fl]
        Nn[j]=N[i]-cut*H[i]+fl
    return Ny,Nn

def extend(p,d,ids,ps,dist,length,avail,dis,cf,cfg,root,cut=0):
    from compute import core
    t,a,x,w=choose_part(p,d,ids,ps,dist,length,avail,dis,cf,cut)
    if len(t)==0:return p,np.zeros_like(p)
    idx=ids[t]
    y,n=add_data(d[0],d[1],d[2],idx,a,x,cut)
    data=(y,n)+tuple(j[idx] for j in d[2:])
    new=core(data,np.arange(len(idx),dtype=np.int64),cfg,root)
    j=np.arange(p.shape[1])[None,:]
    al= (j-a[:,None]).clip(0,p.shape[1]-1)
    est=np.take_along_axis(new,al,axis=1)
    q=p.copy()
    ww=w*cfg.get('partial',1.)
    q[t]=(1.-ww)*p[t]+ww*est
    coverage=np.zeros_like(p)
    coverage[t]=w
    return q,coverage

def cli():
    import sys
    from pathlib import Path
    from analcheck import current,oa
    from gate import new_analog
    root=Path('/work')
    d=pack(read_records(root.parent/'task'))
    for cut in map(int,sys.argv[1:] or [1,2]):
        z,p=current(cut)
        a=np.load(f'ax{cut}.npz')
        b=np.load(f'cf{cut}.npz')
        c=tuple(b[k] for k in ('P','dist','n','k'))
        cfg=json.load(open('settings_res3.json'))
        p0=new_analog(p,a['P'],a['dist'],a['n'],a['k'],z['H'],z['f'],a['dis'],c,{**cfg,'ref_p':p})
        if cut==1:
            cfg['neural']={k[1:]:v for k,v in cfg['neural'].items()}
            cfg['meta']={'m1':'m1.pt'}
        else:
            cfg['neural']={'nnv2':1.}
            cfg['meta']={'m1':'m1v2.pt'}
        q,w=extend(p0,d,z['idx'],a['P'],a['dist'],a['n'],a['k'],a['dis'],c,cfg,root,cut)
        print(cut,'base',oa(p0,z),'extended',oa(q,z),'num',np.sum(w.max(1)>0),flush=True)
        for j in [0,1,2,3,4,5]:
            jj=z['f']==j
            print(j,oa(p0,z,jj),oa(q,z,jj),np.sum(w[jj].max(1)>0),flush=True)
        np.savez(f'/work/partial{cut}.npz',P=q,W=w,Base=p0)
if __name__=='__main__':cli()
