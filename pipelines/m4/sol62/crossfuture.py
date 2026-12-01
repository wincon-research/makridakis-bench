import time
import numpy as np
from numba import njit,prange
from common import *
from analogex import hashwide,custom_candidate

@njit(cache=True,parallel=True)
def downext(y,n,h,pred,ix,cut,step,which,lim=1152):
    w=y.shape[1]
    W=min(lim,w)//step+48//step+2
    S=np.zeros((len(ix)*step,W),np.float32)
    L=np.zeros(len(S),np.int32)
    A=np.zeros(len(S),np.int32)
    real=np.zeros((len(S),W),np.float32)
    for j in prange(len(ix)):
        i=ix[j]
        e=w-cut*h[i]
        s=max(0,w-n[i],e-lim)
        hfit=h[i]
        e2=e+hfit
        for k in range(step):
            end=e2-k
            q=j*step+k
            ln=max(0,(end-s)//step)
            lend=min(ln,max(0,(hfit-k+step-1)//step))
            A[q]=lend
            L[q]=ln
            for g in range(ln):
                t=end-(ln-g)*step
                if which==0:
                    ans=0.
                    to=0.
                    for c in range(t,t+step):
                        v=y[i,c] if c<e else pred[i,c-e]
                        ans+=v
                        to+=c<e
                    val=ans/step
                    rf=to/step
                else:
                    c=t+step-1
                    val=y[i,c] if c<e else pred[i,c-e]
                    rf=1. if c<e else 0.
                S[q,W-ln+g]=val
                real[q,W-ln+g]=rf
    return S,L,A,real

@njit(cache=True,parallel=True)
def ext_index(S,L,A,keys,vals,rowstarts,typ):
    w=S.shape[1]
    for j in prange(len(L)):
        st=w-L[j]+(11 if typ==7 else 10)
        end=min(w-1,w-A[j])
        os=rowstarts[j]
        for k in range(st,end):
            keys[os+k-st]=hashwide(S[j],k,0,typ)
            vals[os+k-st]=j*w+k

@njit(cache=True,parallel=True)
def ext_search(Q,n,h,f,cut,S,L,A,real,idx,typ,keys,vals,bd,bl,bav,bp,bf,bias,bi):
    w=S.shape[1]
    W=Q.shape[1]
    for ii in prange(len(idx)):
        i=idx[ii]
        z=Q[i]; H=h[i];end=W-cut*H-1
        q0=max(0,W-n[i])
        le=min(end-q0+1,104,w)
        if le<=11:continue
        for shift in (0,3,6):
            qe=end-shift
            if qe-q0<(11 if typ==7 else 10):continue
            key=hashwide(z,qe,0,typ)
            if key<0:continue
            lo=np.searchsorted(keys,key,'left')
            hi=np.searchsorted(keys,key,'right')
            if hi-lo>3650:continue
            for qi in range(lo,hi):
                v=vals[qi];r=v//w;k=v%w+shift
                full=max(0,w-A[r]-1-k)
                avail=min(H,w-1-k)
                if k>=w-A[r] or avail<=0:continue
                l=min(le,k-(w-L[r])+1)
                if l<min(le,16):continue
                p=S[r]
                d,s,c,ll=custom_candidate(z,p,end,k,l,f[i],le)
                d+=.14*np.sqrt(1./ll)+.06*(le-l)/le
                if l<16:d+=.018
                penalty=0.008*(1-min(avail/H,1.))+.007*(1-min(full/H,1.))
                d0=d+penalty
                if d0>bd[ii]+bias[ii]:continue
                if d>.14:continue
                bd[ii]=d
                bias[ii]=penalty
                bl[ii]=ll
                bav[ii]=avail
                bi[ii]=r
                for j in range(48):
                    bp[ii,j]=0.;bf[ii,j]=0.
                for j in range(avail):
                    nxt=c+s*p[k+j+1]
                    bp[ii,j]=max(z[end]*.23,min(z[end]*4.,nxt))
                    bf[ii,j]=real[r,k+j+1]

def forecast_cross(d,idx,pred,cut=0,verbose=False,types=(0,4,5,7,9)):
    Y,N,H,M,F,C=d
    bd=np.full(len(idx),1.,np.float32);bl=np.zeros(len(idx),np.int32)
    bav=np.zeros(len(idx),np.int32);bp=np.zeros((len(idx),48),np.float32);bf=np.zeros_like(bp)
    bias=np.zeros(len(idx),np.float32);bi=np.full(len(idx),-1,np.int32)
    pairs=((2,1,3),(2,0,12),(1,0,4))
    now=time.time()
    for fs,ft,k in pairs:
        mask=np.flatnonzero(F[idx]==ft)
        qidx=idx[mask]
        rs=np.flatnonzero((F==fs)&(N-cut*H>=13*k))
        if len(mask)==0 or len(rs)<5:continue
        boo=bd[mask].copy(); blo=bl[mask].copy();bvo=bav[mask].copy()
        bpo=bp[mask].copy();bfo=bf[mask].copy();bso=bias[mask].copy();bio=bi[mask].copy()
        for mode in (0,1):
            S,L,A,real=downext(Y,N,H,pred,rs,cut,k,mode)
            for t in types:
                lo=11 if t==7 else 10
                rowstarts=np.hstack(([0],np.cumsum(np.maximum(0,L-np.maximum(A,1)-lo),dtype=np.int64)))
                keys=np.full(rowstarts[-1],-1,np.int64);va=np.zeros(len(keys),np.int32)
                ext_index(S,L,A,keys,va,rowstarts,t)
                oi=np.argsort(keys);oo=keys[oi]
                oi0=np.searchsorted(oo,0)
                kk=oo[oi0:];vv=va[oi[oi0:]]
                ext_search(Y,N,H,F,cut,S,L,A,real,qidx,t,kk,vv,boo,blo,bvo,bpo,bfo,bso,bio)
                del keys,va,oi,oo,kk,vv
            if verbose:print('fextend',fs,ft,k,mode,(boo<.10).sum(),(boo<.05).sum(),'s',time.time()-now,flush=True)
        bd[mask]=boo;bl[mask]=blo;bav[mask]=bvo;bp[mask]=bpo;bf[mask]=bfo;bias[mask]=bso;bi[mask]=bio
    return bp,bd,bl,bav,bf

def merge_future(p,c,ex,hs,fs,native_dist=None,native_av=None,strength=1.):
    q,dist,ln,av,frac=ex
    pp,dd,ll,aa=c
    idx=np.arange(p.shape[1])[None,:]
    crossw=np.interp(dd,[0.,.045,.07,.095,.12,.155,.18],[1.,1.,.97,.72,.37,.08,0.])
    crossw=crossw[:,None]*(idx<aa[:,None])
    rank=np.where(fs==0,
       np.interp(dist,[0,.035,.066,.085,.102,.125,.14],[.87,.84,.75,.61,.43,.12,0]),
       np.interp(dist,[0,.035,.066,.085,.102,.125,.14],[.86,.81,.72,.58,.50,.18,0]))
    ww=rank[:,None]*np.where(frac>.999,.94,.74+.20*frac)*(idx<av[:,None])*(1.-crossw)
    if native_dist is not None:
        nd=np.minimum(native_dist[:,0,None]+.2*(idx>=native_av[:,0,None]),
                      native_dist[:,2,None]+.2*(idx>=native_av[:,2,None]))
        support=np.interp(nd,[0,.045,.077,.110,.16,.2],[1.,1.,.90,.57,.22,0.])
        ww*=1-.96*support
    ww=(ww*strength).clip(0,1)*(q>0)
    q1=np.where(q>0,q,p)
    return (1.-ww)*p+ww*q1

def cli():
    import argparse
    from pathlib import Path
    from compute import core
    p=argparse.ArgumentParser()
    p.add_argument('--cut',type=int,default=1)
    ag=p.parse_args()
    d=pack(read_records('/task'))
    Y,N,H,M,F,C=d
    cut=ag.cut
    ix=np.load(f'/work/stats{cut}.npz')['idx']
    root=Path('/work')
    z=np.zeros_like(Y)
    for h in np.unique(H):
        sel=H==h;sh=cut*h
        z[sel,sh:]=Y[sel,:Y.shape[1]-sh]
    dcut=(z,N-cut*H,H,M,F,C)
    subset=np.flatnonzero(((F==1)|(F==2))&(N-cut*H>=3))
    cfg=json.load(open('/work/settings_res3.json'))
    if cut==1:
        cfg['neural']={k[1:]:v for k,v in cfg['neural'].items()}
        cfg['meta']={'m1':'m1.pt'}
    else:
        cfg['neural']={'nnv2':1.}
        cfg['meta']={'m1':'m1v2.pt'}
    pf=np.zeros((len(Y),48),np.float32)
    pf[subset]=core(dcut,subset,cfg,root)
    del z,dcut
    ex=forecast_cross(d,ix,pf,cut,True)
    np.savez(f'/work/ext{cut}.npz',P=ex[0],dist=ex[1],n=ex[2],k=ex[3],frac=ex[4],ix=ix)
if __name__=='__main__':cli()
