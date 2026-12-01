from common import *
from numba import njit,prange
from analog import candidate
from analogex import hashwide,hash_index,custom_candidate
import time

@njit(cache=True,parallel=True)
def downsample(y,n,h,ix,cut,step,mode,lim=640):
    W=y.shape[1];ww=min(lim,W)//step
    out=np.zeros((len(ix)*step,ww),np.float32)
    L=np.zeros(len(ix)*step,np.int32)
    for j in prange(len(ix)):
        i=ix[j]
        e=W-cut*h[i]
        s=max(0,W-n[i],e-lim)
        for p in range(step):
            end=e-p
            l=max(0,(end-s)//step)
            for k in range(l):
                q=out[j*step+p,ww-l+k]
                start=end-(l-k)*step
                if mode==0:
                    for m in range(step):q+=y[i,start+m]
                    q/=step
                else:q=y[i,start+step-1]
                out[j*step+p,ww-l+k]=q
            L[j*step+p]=l
    return out,L

@njit(cache=True,parallel=True)
def search(Q,N,H,G,cut,typ,keys,val,ids,Y,L,topd,topl,topv,topp,topid,rr,step):
    w=Y.shape[1]
    W=Q.shape[1]
    for ii in prange(len(ids)):
        i=ids[ii]
        h=H[i]
        a=Q[i]
        e=W-cut*h-1
        minel=max(0,W-N[i])
        if e-minel<11:continue
        maxlen=min(w,104,e-minel+1)
        for shift in range(0,8,3):
            r=e-shift
            if r-minel<(11 if typ in (7,8) else 10):continue
            key=hashwide(a,r,0,typ)
            if key<0:continue
            st=np.searchsorted(keys,key,'left');en=np.searchsorted(keys,key,'right')
            if en-st>4000:continue
            for ix in range(st,en):
                v=val[ix];j=v//w; t=v%w
                ed=t+shift
                av=w-1-ed
                ol=min(maxlen,ed-(w-L[j])+1)
                if av<max(1,h//5) or ol<min(16,maxlen):continue
                d,s,c,ll=custom_candidate(a,Y[j],e,ed,ol,G[i],maxlen)
                d+=.14*np.sqrt(1./ll)+.06*(maxlen-ol)/maxlen
                if ol<16:d+=.018
                if d>.18 or d>=topd[ii]:continue
                topd[ii]=d;topl[ii]=ll;topv[ii]=min(av,h);topid[ii]=rr[j//step]
                for k in range(48):topp[ii,k]=0
                q=Q[i,e]
                for k in range(min(av,h)):
                    p=c+s*Y[j,ed+k+1]
                    topp[ii,k]=max(.24*q,min(4.*q,p))

def cross(d,ids,cut=0,verbose=False,scope='0123'):
    Y,N,H,M,G,C=d
    n=len(ids)
    fullp=np.zeros((n,48),np.float32)
    fulld=np.full(n,1.,np.float32)
    fulll=np.zeros(n,np.int32)
    fullv=np.zeros(n,np.int32)
    fullid=np.full(n,-1,np.int32)
    pairs=[(2,1,3),(2,0,12),(1,0,4),(4,3,5),(4,3,7)]
    t0=time.time()
    for i,(src,target,step) in enumerate(pairs):
        if str(i) not in scope:continue
        tr=np.flatnonzero((G==src)&(N-cut*H>=13*step))
        qi=np.flatnonzero(G[ids]==target)
        if len(tr)<10 or len(qi)==0:continue
        Q=ids[qi]
        D=fulld[qi].copy();L=fulll[qi].copy();A=fullv[qi].copy();P=fullp[qi].copy();J=fullid[qi].copy()
        for mode in (0,1):
            Z,Zn=downsample(Y,N,H,tr,cut,step,mode,lim=1152)
            W=Z.shape[1]
            for typ in (0,4,5,7,9):
                lo=11 if typ==7 else 10
                rt=np.hstack(([0],np.cumsum(np.maximum(0,Zn-1-lo),dtype=np.int64)))
                hh=np.ones_like(Zn)
                f0=np.zeros_like(Zn)
                k,v=hash_index(Z,Zn,hh,f0,0,typ,rt)
                ix=np.argsort(k); kt=k[ix]
                p=np.searchsorted(kt,0); kv=kt[p:]; vt=v[ix[p:]]
                search(Y,N,H,G,cut,typ,kv,vt,Q,Z,Zn,D,L,A,P,J,tr,step)
                del ix,k,v,kt,kv,vt
            if verbose:print(i,mode,((D<.10)&(A>0)).sum(),((D<.040)&(A>0)).sum(),'s',time.time()-t0,flush=True)
        fulld[qi]=D;fulll[qi]=L;fullv[qi]=A;fullp[qi]=P;fullid[qi]=J
    return fullp,fulld,fulll,fullv,fullid

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--cut',type=int,default=1)
    ap.add_argument('--scope',default='01234')
    ag=ap.parse_args()
    d=pack(read_records('/task'))
    ix=np.load(f'/work/stats{ag.cut}.npz')['idx'] if ag.cut else np.arange(len(d[1]))
    p,a,b,c,j=cross(d,ix,cut=ag.cut,verbose=True,scope=ag.scope)
    np.savez(f'/work/cf{ag.cut}.npz',P=p,dist=a,n=b,k=c,match=j,idx=ix)
